# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Workers whose transport drops the system prompt (Codex, other ACP agents,
PTY) hear about the user's own files through their message instead: the same
block the system prompt carries, next to the skills note, with the skills
note's sending rule. Workers that get the system prompt (Claude Code, Pi, dsh
through its persona file) never get it twice.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_os.agent import skills as skills_mod
from agent_os.agent import sub_agent_prompt
from agent_os.agent.sub_agent_prompt import render_sub_agent_prompt, user_files_lines
from agent_os.agents.manifest import ManifestLoader
from agent_os.agents.registry import AgentRegistry
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager, _QueuedPrompt

SID = "s1"
HEADER = ("The user's own preferences, the same in every project. "
          "Read them; they apply to you:")
_MANIFESTS = os.path.join(os.path.dirname(sub_agent_prompt.__file__), os.pardir,
                          "agents", "manifests")


@pytest.fixture(autouse=True)
def old_files(monkeypatch):
    """A project that still keeps DECISIONS.md and LESSONS.md: one Orbital
    could not change to topic files. The rest is in test_topics_views.py."""
    from agent_os.agent import topics
    monkeypatch.setattr(topics, "ENABLED", False)


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    ws.mkdir()
    home.mkdir()
    # No skills anywhere, so only the user-files block can change a message.
    monkeypatch.setenv("ORBITAL_SKILLS_HOME", str(home))
    skills_mod.configure_global_skills_dir(str(tmp_path / "data" / "skills"))
    prefs = tmp_path / "u" / "user_preferences.md"
    memory = tmp_path / "u" / "user_memory.md"
    prefs.parent.mkdir()
    prefs.write_text("Chinese copy goes through db-skill.\n", encoding="utf-8")
    memory.write_text("Works on AI products.\n", encoding="utf-8")
    yield SimpleNamespace(ws=str(ws), home=str(home), glob=str(tmp_path / "data" / "skills"),
                          prefs=str(prefs), memory=str(memory))
    skills_mod.configure_global_skills_dir(None)


def _manager(env, resolver="files"):
    mgr = SubAgentManager(process_manager=MagicMock(),
                          lifecycle_observer=MagicMock(on_message_routed=AsyncMock()))
    mgr._dispatch_async = AsyncMock()
    store = MagicMock()
    store.get_project.return_value = {"workspace": env.ws}
    mgr._project_store = store
    mgr._user_files_resolver = ((lambda: (env.prefs, env.memory))
                                if resolver == "files" else resolver)
    return mgr


def _prompt(message, initiator="user_pinned"):
    return _QueuedPrompt(message=message, dispatch_id="d1",
                         transcript_path="/tmp/t.jsonl", initiator=initiator)


def _adapter(status="resumed", drops=True):
    return SimpleNamespace(_resume_status=(status, None), _drops_system_prompt=drops)


async def _send(mgr, adapter, message, handle="codex", session_id=SID):
    await mgr._dispatch_prompt_locked(adapter, _prompt(message), "p1", session_id, handle)
    return mgr._dispatch_async.await_args.args[3]


def _block(env):
    return "\n".join([HEADER, f"- {env.prefs}   — global preferences",
                      f"- {env.memory}   — what the user has said about themselves"])


# --- one wording, two routes -------------------------------------------------


def test_the_system_prompt_and_the_message_use_the_same_lines(env):
    lines = user_files_lines(env.prefs, env.memory)
    assert "\n".join(lines) == _block(env)
    prompt = render_sub_agent_prompt(env.ws, None, "codex", ["codex"],
                                     global_preferences_path=env.prefs,
                                     user_memory_path=env.memory)
    # On Windows the prompt is one line (lines joined by a space), so the
    # block is checked line by line.
    for line in lines:
        assert line in prompt
    assert user_files_lines("", "") == []


# --- the sending rule ---------------------------------------------------------


async def test_a_prompt_dropping_worker_gets_the_block_once(env):
    mgr = _manager(env)
    adapter = _adapter()
    first = await _send(mgr, adapter, "fix it")
    assert first == f"{_block(env)}\n\nfix it"
    assert "db-skill" not in first  # named, never inlined
    assert await _send(mgr, adapter, "again") == "again"


async def test_a_worker_that_gets_the_system_prompt_gets_no_block(env):
    mgr = _manager(env)
    for adapter in (_adapter(drops=False), SimpleNamespace(_resume_status=("fresh", None))):
        assert await _send(mgr, adapter, "fix it", handle="claude-code") == "fix it"


async def test_neither_file_means_the_message_is_byte_identical(env, tmp_path):
    mgr = _manager(env, resolver=lambda: (str(tmp_path / "a.md"), ""))
    assert await _send(mgr, _adapter("fresh"), "fix it") == "fix it"


async def test_a_file_that_appears_or_empties_sends_it_again(env):
    with open(env.memory, "w", encoding="utf-8") as f:
        f.write("  \n")
    mgr = _manager(env)
    adapter = _adapter()
    first = await _send(mgr, adapter, "one")
    assert first.startswith(HEADER) and env.memory not in first
    assert await _send(mgr, adapter, "two") == "two"
    with open(env.memory, "w", encoding="utf-8") as f:
        f.write("Now with content.\n")
    assert await _send(mgr, adapter, "three") == f"{_block(env)}\n\nthree"
    # Contents changing is not a change: the block holds only paths.
    with open(env.memory, "w", encoding="utf-8") as f:
        f.write("Different content.\n")
    assert await _send(mgr, adapter, "four") == "four"
    with open(env.prefs, "w", encoding="utf-8") as f:
        f.write("")
    fifth = await _send(mgr, adapter, "five")
    assert fifth.startswith(HEADER) and env.prefs not in fifth


async def test_a_worker_whose_thread_started_over_is_told_again(env):
    mgr = _manager(env)
    await _send(mgr, _adapter(), "one")
    assert await _send(mgr, _adapter("resumed"), "two") == "two"
    fresh = _adapter("fresh")
    assert (await _send(mgr, fresh, "three")).startswith(HEADER)
    assert await _send(mgr, fresh, "four") == "four"


async def test_a_command_sent_alone_does_not_spend_it(env):
    mgr = _manager(env)
    adapter = _adapter()
    await mgr._dispatch_prompt_locked(adapter, _prompt("/compact"), "p1", SID, "codex")
    assert mgr._dispatch_async.await_args.args[3] == "/compact"
    assert (await _send(mgr, adapter, "next")).startswith(HEADER)


async def test_a_resolver_failure_still_dispatches(env):
    def boom():
        raise RuntimeError("settings unreadable")
    mgr = _manager(env, resolver=boom)
    assert await _send(mgr, _adapter(), "still goes") == "still goes"


async def test_a_block_failure_still_dispatches(env, monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("disk gone")
    monkeypatch.setattr(sub_agent_prompt, "user_files_lines", boom)
    mgr = _manager(env)
    assert await _send(mgr, _adapter(), "still goes") == "still goes"


async def test_order_first_turn_note_skills_note_user_files_then_message(env):
    path = os.path.join(env.glob, "pdf-tidy")
    os.makedirs(path)
    with open(os.path.join(path, "SKILL.md"), "w", encoding="utf-8") as f:
        f.write("---\nname: pdf-tidy\ndescription: Clean PDFs.\n---\n# pdf-tidy\n")
    mgr = _manager(env)
    adapter = _adapter()
    adapter._orbital_first_turn_note = "SEAT NOTE"
    sent = await _send(mgr, adapter, "go")
    assert sent.startswith("SEAT NOTE\n\nSkills you can use (from Orbital)")
    assert sent.endswith(f"\n\n{_block(env)}\n\ngo")


async def test_the_skills_note_keeps_its_own_rule(env):
    """A user file appearing re-sends the user-files block only, never the
    skills listing."""
    path = os.path.join(env.glob, "pdf-tidy")
    os.makedirs(path)
    with open(os.path.join(path, "SKILL.md"), "w", encoding="utf-8") as f:
        f.write("---\nname: pdf-tidy\ndescription: Clean PDFs.\n---\n# pdf-tidy\n")
    os.unlink(env.memory)
    mgr = _manager(env)
    adapter = _adapter()
    assert "Skills you can use" in await _send(mgr, adapter, "one")
    with open(env.memory, "w", encoding="utf-8") as f:
        f.write("Hello.\n")
    second = await _send(mgr, adapter, "two")
    assert second == f"{_block(env)}\n\ntwo"


def test_a_native_thread_opened_by_the_block_is_known_as_orbitals(env):
    """Session import skips worker threads Orbital started by their opening
    text; with no skills and no recap, this block can be that opening."""
    from agent_os.onboarding.session_import import _titled_by_orbital
    assert _titled_by_orbital(_block(env) + "\n\nfix it")


# --- who drops the system prompt ---------------------------------------------


@pytest.mark.parametrize("slug, route", [
    ("claude_code", "transport"),
    ("pi", "transport"),
    ("dsh", "persona"),      # ACP, but its patch file carries the prompt
    ("codex", None),
    ("cursor", None),
    ("kimi-code", None),
    ("opencode", None),
    ("aider", None),         # PTY
])
def test_system_prompt_route(slug, route):
    manifest = ManifestLoader.load(os.path.normpath(os.path.join(_MANIFESTS, f"{slug}.yaml")))
    assert SubAgentManager._system_prompt_route(manifest) == route


async def _start(env, slug):
    registry = AgentRegistry()
    registry.register(ManifestLoader.load(os.path.normpath(
        os.path.join(_MANIFESTS, f"{slug}.yaml"))))
    setup_engine = MagicMock()
    setup_engine.get_adapter_config.return_value = {
        "command": f"/fake/bin/{slug}", "args": [], "workspace": env.ws,
        "approval_patterns": [], "env": {}, "network_domains": [],
        "interactive": False,
    }
    setup_engine.check_all.return_value = []
    project_store = MagicMock()
    project_store.get_project.return_value = {"workspace": env.ws}
    process_manager = MagicMock()
    process_manager.start = AsyncMock()
    mgr = SubAgentManager(process_manager=process_manager, registry=registry,
                          setup_engine=setup_engine, project_store=project_store)
    with patch("agent_os.daemon_v2.sub_agent_manager.CLIAdapter") as adapter_cls:
        adapter_cls.return_value = AsyncMock()
        result = await mgr.start("p1", slug, session_id="s1")
    assert result.startswith("Started"), result
    return adapter_cls.return_value


@pytest.mark.parametrize("slug, drops", [("pi", False), ("codex", True)])
async def test_the_spawn_marks_whether_the_worker_drops_it(env, slug, drops):
    adapter = await _start(env, slug)
    assert adapter._drops_system_prompt is drops
