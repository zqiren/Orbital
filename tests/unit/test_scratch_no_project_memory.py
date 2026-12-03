# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A session with no project carries no project memory (2026-11-29).

Quick Tasks stops being a visible project; its sessions are the sessions of
the hidden scratch project (``is_scratch``), whose one workspace every quick
task shares. What one quick task wrote there (the four Layer-1 files,
orbital/instructions/, project_goals.md, user_directives.md, skills saved
under orbital/skills) used to ride every later quick task's prompt. Owner
rule: a session started without a project has no project memory in its
prompt, and Orbital's own memory writers never run for it.

User-level content stays exactly as it is: global preferences, "About the
User" and globally installed skills. Nothing on disk is moved or rewritten;
the files are simply no longer read for scratch. Non-scratch prompts are
byte-identical (see test_project_prompt_keeps_every_piece and the cross-tree
dump in the batch report).
"""

from __future__ import annotations

import json
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_os.agent import skills as skills_mod
from agent_os.agent.context import ContextManager
from agent_os.agent.prompt_builder import Autonomy, PromptBuilder, PromptContext
from agent_os.agent.session import Session
from agent_os.agent.workspace_files import WorkspaceFileManager

WS_SEEDS = {
    "orbital/PROJECT_STATE.md": "# State\n\n- focus: SEED-STATE\n",
    "orbital/DECISIONS.md": "# Decisions\n\n- SEED-DECISION chosen\n",
    "orbital/LESSONS.md": "# Lessons\n\n- SEED-LESSON\n",
    "orbital/INDEX.md": "# Index\n\n- docs/ — SEED-INDEX\n",
    "orbital/instructions/style.md": "SEED-INSTRUCTIONS\n",
    "orbital/instructions/project_goals.md": "# Goals\nSEED-GOALS\n",
    "orbital/instructions/user_directives.md": "- SEED-DIRECTIVE\n",
    "orbital/skills/ws-skill/SKILL.md":
        "---\nname: ws-skill\ndescription: SEED-WS-SKILL\n---\nbody\n",
}
WS_MARKERS = ("SEED-STATE", "SEED-DECISION", "SEED-LESSON", "SEED-INDEX",
              "SEED-INSTRUCTIONS", "SEED-GOALS", "SEED-DIRECTIVE", "SEED-WS-SKILL",
              "[Project Instructions]", "## PROJECT DIRECTIVE", "snapshot taken")
USER_MARKERS = ("SEED-USER-MEMORY", "SEED-GLOBAL-PREFS", "SEED-GLOBAL-SKILL",
                "## About the User", "## Global User Preferences")


def _write(root, rel, text):
    path = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


@pytest.fixture
def rig(tmp_path):
    ws = str(tmp_path / "ws")
    for rel, text in WS_SEEDS.items():
        _write(ws, rel, text)
    gdir = str(tmp_path / "global-skills")
    _write(gdir, "g-skill/SKILL.md",
           "---\nname: g-skill\ndescription: SEED-GLOBAL-SKILL\n---\nbody\n")
    umem = _write(str(tmp_path), "user_memory.md", "- SEED-USER-MEMORY\n")
    prefs = _write(str(tmp_path), "user_preferences.md", "SEED-GLOBAL-PREFS\n")
    skills_mod.configure_global_skills_dir(gdir)
    yield ws, umem, prefs
    skills_mod.configure_global_skills_dir(None)


def _ctx(ws, umem, prefs, *, scratch, **extra):
    return PromptContext(
        workspace=ws, model="m", autonomy=Autonomy.HANDS_OFF,
        enabled_agents=[{"handle": "codex", "display_name": "Codex", "type": "cli"}],
        tool_names=["read", "write", "edit", "shell", "remember_about_user"],
        os_type="macos", datetime_now="2026-11-29T12:00", project_name="Quick Tasks",
        agent_name="Assistant", user_memory_path=umem, global_preferences_path=prefs,
        is_scratch=scratch, **extra,
    )


def _manager(ws, ctx):
    session = Session.new("s1", ws)
    files = WorkspaceFileManager(ws)
    files.ensure_dir()
    mgr = ContextManager(session, PromptBuilder(ws), ctx,
                         model_context_limit=200_000, workspace_files=files)
    return mgr, session


def _text(messages) -> str:
    return json.dumps(messages, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 1. what the prompt carries
# ---------------------------------------------------------------------------

def test_scratch_prompt_carries_no_workspace_memory_but_keeps_user_content(rig):
    ws, umem, prefs = rig
    mgr, session = _manager(ws, _ctx(ws, umem, prefs, scratch=True))
    mgr.begin_run()
    session.append({"role": "user", "content": "hello", "source": "user"})
    text = _text(mgr.prepare())
    for marker in WS_MARKERS:
        assert marker not in text, marker
    for marker in USER_MARKERS:
        assert marker in text, marker


def test_project_prompt_keeps_every_piece(rig):
    ws, umem, prefs = rig
    mgr, session = _manager(ws, _ctx(ws, umem, prefs, scratch=False))
    mgr.begin_run()
    session.append({"role": "user", "content": "hello", "source": "user"})
    text = _text(mgr.prepare())
    for marker in WS_MARKERS + USER_MARKERS:
        assert marker in text, marker


def test_scratch_never_gets_the_recovery_context(tmp_path):
    """No PROJECT_STATE.md + an earlier session log: a project session gets
    the earlier session's tail injected; a quick task must not (it is an
    unrelated task's chat)."""
    for scratch, expect in ((False, True), (True, False)):
        ws = str(tmp_path / f"ws-{scratch}")
        _write(ws, "orbital/sessions/older.jsonl",
               json.dumps({"role": "user", "content": "SEED-OLD-SESSION"}) + "\n")
        mgr, session = _manager(ws, _ctx(ws, "", "", scratch=scratch))
        mgr.begin_run()
        text = _text(mgr.prepare())
        assert ("SEED-OLD-SESSION" in text) is expect, scratch
        assert ("[RECOVERY CONTEXT]" in text) is expect, scratch


def test_scratch_layer1_never_schedules_the_memory_editor(rig):
    ws, umem, prefs = rig
    _write(ws, "orbital/DECISIONS.md",
           "# Decisions\n\n" + "".join(f"- decision {i} " + "x" * 400 + "\n" for i in range(200)))
    mgr, session = _manager(ws, _ctx(ws, umem, prefs, scratch=True))
    calls = []
    mgr._on_memory_over_budget = calls.append
    mgr.begin_run()
    text = _text(mgr.prepare())
    assert calls == []
    assert "[MEMORY HYGIENE]" not in text


def test_scratch_skills_keep_global_drop_workspace(rig):
    ws, umem, prefs = rig
    # a workspace skill with a global skill's name no longer shadows it
    _write(ws, "orbital/skills/g-skill/SKILL.md",
           "---\nname: g-skill\ndescription: SEED-WS-SHADOW\n---\nbody\n")
    _, semi, _ = PromptBuilder(ws).build(_ctx(ws, umem, prefs, scratch=True))
    assert "SEED-GLOBAL-SKILL" in semi
    assert "SEED-WS-SKILL" not in semi and "SEED-WS-SHADOW" not in semi
    assert "orbital/skills/" not in semi


# ---------------------------------------------------------------------------
# 2. the prompt no longer invites writing memory
# ---------------------------------------------------------------------------

def test_scratch_memory_text_drops_the_notes_sentence_only(rig):
    ws, umem, prefs = rig
    builder = PromptBuilder(ws)
    ctx = _ctx(ws, umem, prefs, scratch=True)
    text = builder._memory(ctx)
    assert "maintain notes" not in text
    assert "orbital/" not in text and "state files" not in text
    # the rest of the behaviour guidance stays, word for word
    assert text == (
        "After completing a task or answering a question, end your response. "
        "If follow-up is genuinely needed, ask one specific question. "
        "Never present numbered lists of \"Would you like me to...\" options. "
        "When the user's intent is clear, use your tools immediately rather than "
        "describing what you could do."
    )


def test_scratch_who_does_what_does_not_point_at_project_goals(rig):
    ws, umem, prefs = rig
    builder = PromptBuilder(ws)
    scratch = builder._sub_agents(_ctx(ws, umem, prefs, scratch=True))
    assert "project_goals.md" not in scratch
    assert "remember_about_user" in scratch
    project = builder._sub_agents(_ctx(ws, umem, prefs, scratch=False))
    assert "the Preferences in project_goals.md" in project
    assert "under Preferences in\n  project_goals.md for this project" in project


def test_scratch_tail_does_not_suggest_saving_a_skill(rig):
    ws, umem, prefs = rig
    builder = PromptBuilder(ws)
    hot = dict(context_usage_pct=0.9)
    assert "Reflection" not in builder._context_budget(_ctx(ws, umem, prefs, scratch=True, **hot))
    # 2026-12-03 batch 2: no project tail asks for one either; the memory
    # section's "Skill creation" paragraph says when to save a skill.
    assert "Reflection" not in builder._context_budget(_ctx(ws, umem, prefs, scratch=False, **hot))


def test_scratch_prompt_does_not_depend_on_workspace_memory(rig):
    """Nothing moves into the cached prefix: scratch's cached part is the
    same bytes whether or not the workspace holds memory, and the whole
    scratch prompt is shorter than the project one."""
    ws, umem, prefs = rig
    builder = PromptBuilder(ws)
    cached_full, semi_full, _ = builder.build(_ctx(ws, umem, prefs, scratch=True))
    empty = os.path.join(os.path.dirname(ws), "empty-ws")
    os.makedirs(empty)
    cached_empty, semi_empty, _ = PromptBuilder(empty).build(_ctx(empty, umem, prefs, scratch=True))
    assert cached_full.replace(ws, "<WS>") == cached_empty.replace(empty, "<WS>")
    assert semi_full.replace(ws, "<WS>") == semi_empty.replace(empty, "<WS>")


# ---------------------------------------------------------------------------
# 3. Orbital's own memory writers do not run for scratch
# ---------------------------------------------------------------------------

def _agent_manager(tmp_path, *, scratch):
    from agent_os.daemon_v2.agent_manager import AgentManager
    projects = {"p1": {"project_id": "p1", "name": "Quick Tasks", "workspace": str(tmp_path),
                       "is_scratch": scratch}}
    store = MagicMock()
    store.get_project = MagicMock(side_effect=lambda pid: projects.get(pid))
    store.list_projects = MagicMock(return_value=list(projects.values()))
    ws = MagicMock()
    sub = MagicMock()
    sub.list_active = MagicMock(return_value=[])
    sub.stop = AsyncMock()
    sub.stop_all = AsyncMock()
    return AgentManager(project_store=store, ws_manager=ws, sub_agent_manager=sub,
                        activity_translator=MagicMock(), process_manager=MagicMock())


async def _start(tmp_path, *, scratch):
    from agent_os.daemon_v2.models import AgentConfig
    mgr = _agent_manager(tmp_path, scratch=scratch)
    session = Session.new("chat0001", str(tmp_path))
    config = AgentConfig(workspace=str(tmp_path), model="gpt-4", api_key="sk-test",
                         is_scratch=scratch)
    with patch("agent_os.daemon_v2.agent_manager.LLMProvider"), \
         patch("agent_os.daemon_v2.agent_manager.ToolRegistry") as MockReg, \
         patch("agent_os.daemon_v2.agent_manager.PromptBuilder"), \
         patch("agent_os.daemon_v2.agent_manager.ContextManager"), \
         patch("agent_os.daemon_v2.agent_manager.AgentLoop") as MockLoop, \
         patch("agent_os.daemon_v2.agent_manager.AutonomyInterceptor"):
        reg = MagicMock()
        reg.tool_names.return_value = ["read", "write", "edit"]
        MockReg.return_value = reg
        loop = MagicMock()
        loop.run = AsyncMock()
        MockLoop.return_value = loop
        await mgr.start_agent("p1", config, session=session)
        kwargs = MockLoop.call_args.kwargs
        registered = [c.args[0] for c in reg.register.call_args_list if c.args]
        # checkpoint_state is deleted (2026-12-03): no session registers it.
        has_checkpoint = any(getattr(t, "name", None) == "checkpoint_state"
                             for t in registered)
    return kwargs, has_checkpoint


@pytest.mark.asyncio
async def test_scratch_loop_gets_no_memory_pass_and_no_checkpoint_tool(tmp_path):
    kwargs, has_checkpoint = await _start(tmp_path, scratch=True)
    assert kwargs["on_session_end_refresh"] is None
    assert kwargs["on_session_end"] is None
    assert has_checkpoint is False


@pytest.mark.asyncio
async def test_project_loop_keeps_memory_pass_without_a_checkpoint_tool(tmp_path):
    kwargs, has_checkpoint = await _start(tmp_path, scratch=False)
    assert callable(kwargs["on_session_end_refresh"])
    assert callable(kwargs["on_session_end"])
    assert has_checkpoint is False


@pytest.mark.asyncio
async def test_pinned_consolidation_skips_scratch(tmp_path):
    from agent_os.daemon_v2.pinned_consolidation import PinnedConsolidationCoordinator
    for scratch in (True, False):
        mgr = MagicMock()
        mgr.manager_ready = MagicMock(return_value=True)
        mgr.get_session = MagicMock(return_value=None)
        mgr._load_session_from_disk = MagicMock(return_value=None)
        store = MagicMock()
        store.get_project = MagicMock(return_value={
            "project_id": "p1", "workspace": str(tmp_path), "is_scratch": scratch})
        coord = PinnedConsolidationCoordinator(mgr, store)
        with patch("agent_os.agent.workspace_files.run_session_end_routine",
                   new=AsyncMock(return_value="no_delta")):
            await coord._run_pass(("p1", "s1"), "unpin")
        # scratch returns before even looking the session up
        assert mgr.get_session.called is (not scratch), scratch
