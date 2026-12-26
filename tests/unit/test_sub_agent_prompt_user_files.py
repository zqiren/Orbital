# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Workers hear about the user's own files (global preferences, about the
user) the way they hear about the project files: by absolute path, never
inlined. A file is named only when it holds something, so a worker is never
sent to a read that fails or returns nothing; with neither file the prompt is
byte-identical to before.
"""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_os.agent import sub_agent_prompt
from agent_os.agent.sub_agent_prompt import render_sub_agent_prompt
from agent_os.agents.manifest import ManifestLoader
from agent_os.agents.registry import AgentRegistry
from agent_os.daemon_v2.agent_manager import AgentManager
from agent_os.daemon_v2.settings_store import GlobalSettings
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager

HEADER = ("The user's own preferences, the same in every project. "
          "Read them; they apply to you:")


@pytest.fixture
def files(tmp_path):
    prefs = tmp_path / "home" / "user_preferences.md"
    memory = tmp_path / "home" / "user_memory.md"
    prefs.parent.mkdir()
    prefs.write_text("Chinese copy goes through db-skill.\n", encoding="utf-8")
    memory.write_text("Works on AI products.\n", encoding="utf-8")
    return str(prefs), str(memory)


@pytest.fixture
def ws(tmp_path):
    path = tmp_path / "proj"
    path.mkdir()
    return str(path)


@pytest.fixture
def old_files(monkeypatch):
    """A project that still keeps DECISIONS.md and LESSONS.md: one Orbital
    could not change to topic files. The rest is in test_topics_views.py."""
    from agent_os.agent import topics
    monkeypatch.setattr(topics, "ENABLED", False)


@pytest.fixture(autouse=True)
def multiline(monkeypatch):
    monkeypatch.setattr(sub_agent_prompt, "_single_line_prompt", lambda: False)


def _render(ws, *, pinned=False, **kw):
    return render_sub_agent_prompt(ws, None, "codex", ["codex"], pinned=pinned, **kw)


@pytest.mark.parametrize("pinned", [False, True])
def test_both_files_named_for_dispatched_and_pinned(ws, files, pinned):
    prefs, memory = files
    text = _render(ws, pinned=pinned, global_preferences_path=prefs,
                   user_memory_path=memory)
    lines = text.splitlines()
    at = lines.index(HEADER)
    assert lines[at + 1] == f"- {prefs}   — global preferences"
    assert lines[at + 2] == f"- {memory}   — what the user has said about themselves"
    # Next to the project files: after their paragraph, before own memory.
    assert lines.index("You have your own long-term memory at:") > at
    assert any(l.startswith("They guide your work.") for l in lines[:at])
    # Named, never inlined.
    assert "db-skill" not in text and "AI products" not in text


@pytest.mark.parametrize("content", ["", "  \n\t\n"])
def test_empty_or_whitespace_file_is_left_out(ws, files, content):
    prefs, memory = files
    with open(memory, "w", encoding="utf-8") as f:
        f.write(content)
    text = _render(ws, global_preferences_path=prefs, user_memory_path=memory)
    assert f"- {prefs}   — global preferences" in text
    assert memory not in text


def test_missing_file_is_left_out(ws, files, tmp_path):
    _, memory = files
    text = _render(ws, global_preferences_path=str(tmp_path / "nope.md"),
                   user_memory_path=memory)
    assert "nope.md" not in text
    assert memory in text


@pytest.mark.parametrize("pinned", [False, True])
def test_neither_file_is_byte_identical_to_today(ws, tmp_path, pinned):
    plain = _render(ws, pinned=pinned)
    absent = _render(ws, pinned=pinned,
                     global_preferences_path=str(tmp_path / "a.md"),
                     user_memory_path=str(tmp_path / "b.md"))
    assert absent == plain
    assert HEADER not in plain


def test_user_memory_toggle_off_leaves_it_out(ws, files):
    prefs, memory = files
    text = _render(ws, global_preferences_path=prefs, user_memory_path="")
    assert prefs in text
    assert memory not in text and "about themselves" not in text


def test_single_line_prompt_carries_the_block(ws, files, monkeypatch):
    monkeypatch.setattr(sub_agent_prompt, "_single_line_prompt", lambda: True)
    prefs, memory = files
    text = _render(ws, global_preferences_path=prefs, user_memory_path=memory)
    assert "\n" not in text
    assert f"{HEADER} - {prefs}   — global preferences - {memory}" in text


# ---------------------------------------------------------------------------
# Caller level: the paths travel from global settings to the worker prompt.
# ---------------------------------------------------------------------------


def _agent_manager(global_settings) -> AgentManager:
    settings_store = MagicMock()
    settings_store.get = MagicMock(return_value=global_settings)
    project_store = MagicMock()
    project_store.get_project = MagicMock(
        return_value={"project_id": "p1", "name": "P", "workspace": "/tmp/p1"})
    credential_store = MagicMock()
    credential_store.get_api_key = MagicMock(return_value=None)
    return AgentManager(
        project_store=project_store, ws_manager=MagicMock(),
        sub_agent_manager=MagicMock(), activity_translator=MagicMock(),
        process_manager=MagicMock(), provider_registry=MagicMock(),
        settings_store=settings_store, credential_store=credential_store,
    )


@pytest.mark.parametrize("gs", [
    GlobalSettings(),
    GlobalSettings(user_preferences_path="/c/p.md", user_memory_path="/c/m.md"),
    GlobalSettings(user_memory_enabled=False, user_memory_path="/c/m.md"),
    None,
])
def test_worker_paths_are_the_managers_paths(gs):
    """One resolution: the worker's pair is exactly what the manager's config
    carries, defaults and the user-memory toggle included."""
    mgr = _agent_manager(gs)
    cfg = mgr._build_agent_config_from_project("p1")
    assert mgr.user_file_paths() == (cfg.global_preferences_path, cfg.user_memory_path)


_PI_YAML = os.path.join(os.path.dirname(sub_agent_prompt.__file__), os.pardir,
                        "agents", "manifests", "pi.yaml")


async def _start_pi(ws, pinned, user_files_resolver):
    registry = AgentRegistry()
    registry.register(ManifestLoader.load(os.path.normpath(_PI_YAML)))
    setup_engine = MagicMock()
    setup_engine.get_adapter_config.return_value = {
        "command": "/fake/bin/pi", "args": ["--mode", "rpc"], "workspace": ws,
        "approval_patterns": [], "env": {}, "network_domains": [],
        "interactive": False,
    }
    setup_engine.check_all.return_value = []
    project_store = MagicMock()
    project_store.get_project.return_value = {"workspace": ws}
    process_manager = MagicMock()
    process_manager.start = AsyncMock()
    mgr = SubAgentManager(process_manager=process_manager, registry=registry,
                          setup_engine=setup_engine, project_store=project_store)
    mgr._user_files_resolver = user_files_resolver
    with patch("agent_os.daemon_v2.sub_agent_manager.CLIAdapter") as adapter_cls:
        adapter_cls.return_value = AsyncMock()
        result = await mgr.start("p1", "pi", session_id="s1", pinned=pinned)
    assert result.startswith("Started Pi"), result
    return adapter_cls.call_args.kwargs["transport"]._system_prompt


@pytest.mark.parametrize("pinned", [False, True])
async def test_start_puts_the_resolved_paths_in_the_worker_prompt(ws, files, pinned, old_files):
    prefs, memory = files
    mgr = _agent_manager(GlobalSettings(user_preferences_path=prefs,
                                        user_memory_path=memory))
    prompt = await _start_pi(ws, pinned, mgr.user_file_paths)
    assert HEADER in prompt
    assert f"- {prefs}   — global preferences" in prompt
    assert f"- {memory}   — what the user has said about themselves" in prompt


async def test_start_without_a_resolver_or_with_a_failing_one_still_renders(ws):
    def boom():
        raise RuntimeError("settings unreadable")
    for resolver in (None, boom):
        prompt = await _start_pi(ws, False, resolver)
        assert prompt and HEADER not in prompt
