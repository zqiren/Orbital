# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A pinned worker's first message carries the project's state, decisions and
lessons, once, through the built-in agent's own injected view. It is part of
the worker thread's cached prefix, so it is never sent again: not when the
files change, not after a daemon restart.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_os.agent import memory_entries, skills as skills_mod, sub_agent_prompt
from agent_os.agent.session import Session
from agent_os.agent.sub_agent_prompt import (
    START_MEMORY_BUDGETS, START_MEMORY_FOOTER, START_MEMORY_HEADER,
    start_memory_block,
)
from agent_os.daemon_v2.lifecycle_observer import LifecycleObserver
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager, _QueuedPrompt

FILES = {
    "PROJECT_STATE.md": "# State\n\n- Shipping the kite app.\n",
    "DECISIONS.md": "# Decisions\n\n- Kites are blue.\n  because the sky is\n",
    "LESSONS.md": "# Lessons\n\n- Never fly in a storm.\n",
}


def _write(ws, files):
    os.makedirs(os.path.join(ws, "orbital"), exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(ws, "orbital", name), "w", encoding="utf-8") as f:
            f.write(text)


@pytest.fixture
def env(tmp_path, monkeypatch):
    home, ws = tmp_path / "home", tmp_path / "ws"
    home.mkdir()
    ws.mkdir()
    monkeypatch.setenv("ORBITAL_SKILLS_HOME", str(home))
    skills_mod.configure_global_skills_dir(str(tmp_path / "data" / "skills"))
    _write(str(ws), FILES)
    session = Session.new("s1", str(ws))
    session.set_pinned_target("codex")
    yield SimpleNamespace(ws=str(ws), session=session,
                          project={"workspace": str(ws)})
    skills_mod.configure_global_skills_dir(None)


def _manager(env):
    """A manager as after a daemon start: nothing in memory, the chat log on
    disk, and the real observer writing the real dispatch markers."""
    async def inject(project_id, content, *, session_id=None, meta=None):
        env.session.append({"role": "system", "content": content,
                            "source": "daemon", "_meta": meta})
    agent_manager = MagicMock()
    agent_manager.inject_system_message = AsyncMock(side_effect=inject)
    observer = LifecycleObserver(agent_manager, MagicMock())
    mgr = SubAgentManager(process_manager=MagicMock(), lifecycle_observer=observer)
    mgr._dispatch_async = AsyncMock()
    mgr._build_recap = AsyncMock(return_value="")
    store = MagicMock()
    store.get_project.side_effect = lambda pid: env.project
    mgr._project_store = store
    mgr._session_resolver = lambda pid, sid: env.session
    return mgr


def _adapter(status="fresh"):
    return SimpleNamespace(_resume_status=(status, None))


_n = 0


async def _send(mgr, adapter, message, handle="codex", **kw):
    global _n
    _n += 1
    kw.setdefault("initiator", "user_pinned")
    await mgr._dispatch_prompt_locked(
        adapter, _QueuedPrompt(message=message, dispatch_id=f"d{_n}",
                               transcript_path="/tmp/t.jsonl", **kw),
        "p1", "s1", handle)
    return mgr._dispatch_async.await_args.args[3]


# --- the text -----------------------------------------------------------------


def test_the_block_is_the_built_in_agents_view_of_the_three_files(env):
    _write(env.ws, {"INDEX.md": "- secret-map — not sent\n"})
    block = start_memory_block(env.ws)
    assert block.startswith(START_MEMORY_HEADER + "\n\n[")
    assert block.endswith("\n\n" + START_MEMORY_FOOTER)
    at = -1
    for key, name in (("state", "PROJECT_STATE.md"), ("decisions", "DECISIONS.md"),
                      ("lessons", "LESSONS.md")):
        path = os.path.join(env.ws, "orbital", name)
        view = memory_entries.inject_view(
            FILES[name], key, START_MEMORY_BUDGETS[key]).strip()
        assert block.index(f"[{path}]\n{view}") > at
        at = block.index(f"[{path}]")
    assert "secret-map" not in block


def test_identical_files_give_byte_identical_text(env):
    first = start_memory_block(env.ws)
    _write(env.ws, FILES)
    os.utime(os.path.join(env.ws, "orbital", "LESSONS.md"), (1, 1))
    assert start_memory_block(env.ws).encode() == first.encode()


def test_a_mature_project_sends_about_6000_tokens(env):
    # One section a file: the fold keeps the newest entries.
    assert START_MEMORY_BUDGETS == {"state": 2000, "decisions": 2000, "lessons": 2000}
    names = {"PROJECT_STATE.md": "Fact", "DECISIONS.md": "Choice", "LESSONS.md": "Lesson"}
    _write(env.ws, {name: "## Area\n" + "".join(
        f"- {word} {i:03d}: " + "word " * 40
        + f"\n  <!--mem id:{word[0].lower()}{i:07d} created:2026-01-01 "
          f"touched:2026-{1 + i // 28:02d}-{1 + i % 28:02d}-->\n"
        for i in range(200)) for name, word in names.items()})
    block = start_memory_block(env.ws)
    assert 5000 < memory_entries.est_tokens(block) < 6200
    for name, word in names.items():
        shown = [i for i in range(200) if f"- {word} {i:03d}:" in block]
        assert len(shown) > 20 and shown == list(range(200 - len(shown), 200))
        assert f"[{200 - len(shown)} more entries in this section not shown — read orbital/{name}" in block


def test_a_lower_budget_folds_the_same_way(env, monkeypatch):
    text = "# Lessons\n\n" + "".join(
        f"- Lesson {i} about kites.\n  detail {i} " + "word " * 60 + "\n" for i in range(40))
    _write(env.ws, {"LESSONS.md": text})
    monkeypatch.setitem(START_MEMORY_BUDGETS, "lessons", 900)
    assert memory_entries.inject_view(text, "lessons", 900).strip() in start_memory_block(env.ws)


@pytest.mark.parametrize("files", [
    {}, {"PROJECT_STATE.md": "", "DECISIONS.md": "# Decisions\n\n## Product\n",
         "LESSONS.md": memory_entries.ensure_format_header("", "lessons")}])
def test_nothing_recorded_gives_no_text(tmp_path, files):
    _write(str(tmp_path), files)
    assert start_memory_block(str(tmp_path)) == ""


# --- once per worker thread -----------------------------------------------------


async def test_the_first_message_carries_it_and_the_second_does_not(env):
    mgr, adapter = _manager(env), _adapter()
    assert await _send(mgr, adapter, "one") == f"{start_memory_block(env.ws)}\n\none"
    assert await _send(mgr, adapter, "two") == "two"
    # The chat's own rows hold only what the user typed.
    assert START_MEMORY_HEADER not in str(env.session.get_messages())


async def test_changed_files_never_send_it_again(env):
    mgr, adapter = _manager(env), _adapter()
    await _send(mgr, adapter, "one")
    _write(env.ws, {"DECISIONS.md": "- Kites are red now.\n"})
    assert await _send(mgr, adapter, "two") == "two"
    assert await _send(mgr, _adapter("resumed"), "three") == "three"


async def test_a_daemon_restart_never_sends_it_again(env):
    await _send(_manager(env), _adapter(), "one")
    env.session = Session.load(env.session.filepath)
    assert await _send(_manager(env), _adapter("resumed"), "two") == "two"


async def test_a_thread_that_started_over_gets_it_again(env):
    mgr = _manager(env)
    await _send(mgr, _adapter(), "one")
    fresh = _adapter()
    assert (await _send(mgr, fresh, "two")).startswith(START_MEMORY_HEADER)
    assert await _send(mgr, fresh, "three") == "three"


async def test_files_written_after_the_first_message_are_not_sent(env):
    for name in FILES:
        os.unlink(os.path.join(env.ws, "orbital", name))
    mgr, adapter = _manager(env), _adapter()
    assert await _send(mgr, adapter, "one") == "one"
    _write(env.ws, FILES)
    assert await _send(mgr, adapter, "two") == "two"
    assert await _send(_manager(env), _adapter("resumed"), "three") == "three"


async def test_a_failed_send_leaves_it_due(env):
    mgr, adapter = _manager(env), _adapter()
    mgr._dispatch_async.side_effect = RuntimeError("pipe closed")
    with pytest.raises(RuntimeError):
        await _send(mgr, adapter, "one")
    mgr._dispatch_async.side_effect = None
    assert (await _send(mgr, adapter, "one")).startswith(START_MEMORY_HEADER)


async def test_a_command_sent_alone_does_not_spend_it(env):
    mgr = _manager(env)
    assert await _send(mgr, _adapter(), "/compact") == "/compact"
    # Also when the daemon restarted in between.
    assert (await _send(_manager(env), _adapter("resumed"), "go")).startswith(
        START_MEMORY_HEADER)


# --- pinned sessions only ---------------------------------------------------------


async def test_a_worker_orbital_dispatched_gets_nothing_until_the_user_pins_it(env):
    mgr, adapter = _manager(env), _adapter()
    assert await _send(mgr, adapter, "brief", initiator="management_agent") == "brief"
    # The user takes it over: the rebuild resumes its thread.
    assert (await _send(mgr, _adapter("resumed"), "hi")).startswith(START_MEMORY_HEADER)


@pytest.mark.parametrize("initiator", ["user_pinned", "queue_item"])
async def test_a_session_not_pinned_to_this_worker_gets_nothing(env, initiator):
    for pin in (None, "claude-code"):
        env.session.set_pinned_target(pin)
        assert await _send(_manager(env), _adapter(), "go", initiator=initiator) == "go"


async def test_an_automation_run_leaves_it_for_the_users_first_message(env):
    mgr, adapter = _manager(env), _adapter()
    assert await _send(mgr, adapter, "task", initiator="queue_item") == "task"
    # Read from the chat log, as after a restart.
    mgr, adapter = _manager(env), _adapter("resumed")
    assert (await _send(mgr, adapter, "one")).startswith(START_MEMORY_HEADER)
    assert await _send(_manager(env), _adapter("resumed"), "two") == "two"


@pytest.mark.parametrize("kw", [{"daemon_turn": True}, {"daemon_turn": True, "hidden": True}])
async def test_a_daemon_turn_neither_carries_nor_spends_it(env, kw):
    mgr, adapter = _manager(env), _adapter()
    assert await _send(mgr, adapter, "[MEMORY] record", **kw) == "[MEMORY] record"
    assert (await _send(mgr, adapter, "one")).startswith(START_MEMORY_HEADER)
    assert await _send(mgr, adapter, "[MEMORY] record", **kw) == "[MEMORY] record"


async def test_a_record_fork_turn_carries_nothing(env, monkeypatch):
    from agent_os.daemon_v2 import record_fork
    sent = []

    async def run_fork(transport, text, **kw):
        sent.append(text)
        return record_fork.ForkOutcome(True, "")
    monkeypatch.setattr(record_fork, "run_fork", run_fork)
    mgr, adapter = _manager(env), _adapter()
    adapter._transport = SimpleNamespace(can_fork_record=True, start_spec=None)
    mgr._adapters[("p1", "s1")] = {"codex": adapter}
    assert (await mgr.run_record_fork("p1", "s1", "codex", "[MEMORY] record",
                                      workspace=env.ws)).ok
    assert sent == ["[MEMORY] record"]
    # And it did not use up the user's first message.
    assert (await _send(mgr, adapter, "one")).startswith(START_MEMORY_HEADER)


async def test_quick_tasks_get_nothing(env):
    env.project = {"workspace": env.ws, "is_scratch": True}
    assert await _send(_manager(env), _adapter(), "go") == "go"


# --- around it ----------------------------------------------------------------


async def test_it_sits_between_the_user_files_and_the_conversation(env, tmp_path):
    prefs = tmp_path / "user_preferences.md"
    prefs.write_text("Short answers.\n", encoding="utf-8")
    mgr, adapter = _manager(env), _adapter()
    mgr._user_files_resolver = lambda: (str(prefs), "")
    adapter._drops_system_prompt = True
    mgr._build_recap = AsyncMock(return_value="RECAP\n\n")
    sent = await _send(mgr, adapter, "go")
    assert sent.startswith("The user's own preferences")
    assert sent.endswith(f"\n\n{start_memory_block(env.ws)}\n\nRECAP\n\ngo")


async def test_a_block_failure_still_dispatches(env, monkeypatch):
    def boom(*a):
        raise RuntimeError("disk gone")
    monkeypatch.setattr(sub_agent_prompt, "start_memory_block", boom)
    assert await _send(_manager(env), _adapter(), "still goes") == "still goes"


def test_a_native_thread_opened_by_the_block_is_known_as_orbitals(env):
    from agent_os.onboarding.session_import import _titled_by_orbital
    assert _titled_by_orbital(start_memory_block(env.ws) + "\n\nfix it")
