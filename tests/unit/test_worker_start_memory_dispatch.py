# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A pinned worker's first message carries the project's state, decisions and
lessons, once: pinned entries and the newest ones, a line each. It is part of
the worker thread's cached prefix, so it is never sent again: not when the
files change, not after a daemon restart.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_os.agent import agent_notes, memory_entries, skills as skills_mod, sub_agent_prompt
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


@pytest.fixture(autouse=True)
def old_files(monkeypatch):
    """A project that still keeps DECISIONS.md and LESSONS.md: one Orbital
    could not change to topic files. The rest is in test_topics_views.py."""
    from agent_os.agent import topics
    monkeypatch.setattr(topics, "ENABLED", False)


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


def test_the_block_holds_the_three_files_in_order(env):
    _write(env.ws, {"INDEX.md": "- secret-map — not sent\n"})
    path = lambda name: os.path.join(env.ws, "orbital", name)  # noqa: E731
    # Least often changed first.
    files = [
        f"[{path('LESSONS.md')}]\n# Lessons\n- Never fly in a storm.",
        f"[{path('DECISIONS.md')}]\n# Decisions\n- Kites are blue.",
        f"[{path('PROJECT_STATE.md')}]\n# State\n- Shipping the kite app."]
    assert start_memory_block(env.ws) == "\n\n".join(
        [START_MEMORY_HEADER, *files, START_MEMORY_FOOTER])

    # The notes other agents keep come before them.
    notes_dir = os.path.join(env.ws, ".workbuddy", "memory")
    os.makedirs(notes_dir)
    with open(os.path.join(notes_dir, "2026-11-05.md"), "w", encoding="utf-8") as f:
        f.write("- The kite's string is forty metres long.\n")
    notes = agent_notes.section(env.ws, "codex")
    assert "string is forty metres" in notes
    assert start_memory_block(env.ws, "codex") == "\n\n".join(
        [START_MEMORY_HEADER, notes, *files, START_MEMORY_FOOTER])


def test_identical_files_give_byte_identical_text(env):
    first = start_memory_block(env.ws)
    _write(env.ws, FILES)
    os.utime(os.path.join(env.ws, "orbital", "LESSONS.md"), (1, 1))
    assert start_memory_block(env.ws).encode() == first.encode()


def test_a_mature_project_sends_about_6000_tokens(env):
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
        path = os.path.join(env.ws, "orbital", name)
        assert f"\n{200 - len(shown)} older " in block and f" in {path}; read it when" in block


# --- which entries ------------------------------------------------------------

PATH = "/ws/orbital/FILE.md"


def _entry(text, day=None, *detail, tag="", created="2026-01-01"):
    touched = f" touched:{day}" if day else ""
    return "\n".join([f"- {text}", f"  <!--mem id:x1 created:{created}{touched}{tag}-->",
                      *(f"  {d}" for d in detail)]) + "\n"


def _view(text, key="decisions", budget=2000):
    view = memory_entries.newest_view(text, key, budget, PATH)
    assert memory_entries.est_tokens(view) <= budget
    assert "<!--" not in view
    return view


def _bullets(view):
    return [ln for ln in view.split("\n") if ln.startswith("- ")]


@pytest.mark.parametrize("key", ["state", "decisions", "lessons"])
def test_the_newest_entries_win_over_one_per_section(key):
    # Newest at the end of the file, a section each: the shape that used to
    # show only the top of the file.
    text = memory_entries.ensure_format_header("# Title\n\n" + "".join(
        f"## Topic {i}\n" + _entry(f"Entry {i} " + "word " * 40,
                                   f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}") + "\n"
        for i in range(120)), key)
    view = _view(text, key)
    n = len(_bullets(view))
    assert n > 20
    lines = view.split("\n")
    assert lines[0] == "# Title"
    assert [ln.split(" word")[0] for ln in lines[1:-1]] == [
        x for i in range(120 - n, 120) for x in (f"## Topic {i}", f"- Entry {i}")]
    noun = {"state": "state entries", "decisions": "decisions", "lessons": "lessons"}[key]
    assert lines[-1].startswith(f"{120 - n} older {noun} are in {PATH}; read it when the task may")


def test_touched_then_created_then_the_later_line():
    filler = " word" * 40
    text = (_entry("untouched, created late" + filler, created="2026-05-02")
            + _entry("same day, first" + filler, "2026-05-01")
            + _entry("same day, second" + filler, "2026-05-01")
            + _entry("touched long ago" + filler, "2026-02-01", created="2026-02-01"))
    # Room for two of the four, then for three.
    assert [b.split(" word")[0] for b in _bullets(_view(text, budget=160))] == [
        "- untouched, created late", "- same day, second"]
    three = _view(text, budget=210)
    assert [b.split(" word")[0] for b in _bullets(three)] == [
        "- untouched, created late", "- same day, first", "- same day, second"]
    assert three.endswith(f"\n1 older decision is in {PATH}; read it when the task "
                          "may depend on an earlier decision.")


def test_a_pinned_entry_is_always_shown_in_its_place():
    text = "## Old\n" + _entry("The pinned rule", "2020-01-01", tag=" tag:pinned") + "## New\n" + "".join(
        _entry(f"Entry {i} " + "word " * 40, "2026-06-01") for i in range(100))
    view = _view(text)
    assert view.startswith("## Old\n- The pinned rule\n## New\n- Entry ")
    assert "- Entry 99 " in view


def test_only_headings_with_a_shown_entry_and_all_levels_of_them():
    text = "# T\n\n## Empty\n\n## A\n\n### A1\n" + _entry("one", "2026-01-01") + "\n## B\n" + _entry("two", "2026-01-02")
    assert _view(text) == "# T\n## A\n### A1\n- one\n## B\n- two"


def test_over_long_headlines_are_cut_and_the_ten_newest_still_show():
    for word in ("word ", "字"):
        view = _view("".join(
            f"## S{i}\n" + _entry(f"Entry {i} " + word * 4000, f"2026-01-{i + 1:02d}")
            for i in range(28)))
        shown = _bullets(view)
        assert [b.split(" ")[2] for b in shown[-10:]] == [str(i) for i in range(18, 28)]
        assert all(b.endswith("…") for b in shown)


def test_one_long_headline_with_room_for_it_is_left_whole():
    text = _entry("long " + "word " * 900, "2026-01-01") + _entry("short", "2026-01-02")
    assert "…" not in _view(text)


def test_more_pinned_text_than_room_stays_within_budget():
    view = _view("".join(_entry(f"P{i} " + "word " * 300, "2026-01-01", tag=" tag:pinned")
                         for i in range(100)))
    assert _bullets(view)[-1].startswith("- P99 ")


def test_decisions_and_lessons_never_show_detail():
    for key in ("decisions", "lessons"):
        assert _view(_entry("Blue", "2026-01-01", "because the sky is"), key) == "- Blue"


def test_state_detail_fills_the_room_left_newest_first():
    text = "".join(_entry(f"Fact {i}", f"2026-01-0{i}", f"detail {i} " + "word " * 100)
                   for i in (3, 1, 2))
    assert [i for i in (1, 2, 3) if f"  detail {i} " in _view(text, "state")] == [1, 2, 3]
    view = _view(text, "state", budget=300)
    assert [ln.split(" word")[0] for ln in view.split("\n")] == [
        "- Fact 3", "  detail 3", "- Fact 1", "- Fact 2", "  detail 2"]


def test_old_shapes_still_count_as_entries():
    assert _view("## 1. Use blue\nbecause the sky is\n") == "- Use blue"
    assert _view("## Now\nShipping kites.\n", "state") == "## Now\n- Shipping kites."
    assert _view("Just a paragraph.\n", "state") == "Just a paragraph."
    assert _view("") == _view(None) == ""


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
