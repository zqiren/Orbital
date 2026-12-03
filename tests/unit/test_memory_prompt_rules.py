# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Runtime-agent memory rules (spec 089 §4.5).

The Antler failure was not a memory failure: the rule naming the source of
truth was in the prompt verbatim, and the agent drafted from a derivative it
described as aligned and cited a file it never opened. These rules say what to
do with a pointer — to a source of truth, or to an archived entry.
"""

from agent_os.agent.prompt_builder import (
    Autonomy, PromptBuilder, PromptContext,
)


def _ctx(**overrides) -> PromptContext:
    base = dict(
        workspace="/ws", model="m", autonomy=Autonomy.HANDS_OFF,
        enabled_agents=[], tool_names=["read", "grep"], os_type="macos",
        datetime_now="2026-09-19T12:00",
    )
    base.update(overrides)
    return PromptContext(**base)


def _memory(**overrides) -> str:
    return PromptBuilder()._memory(_ctx(**overrides))


def test_follow_the_pointer_rule():
    text = _memory()
    assert "source of truth" in text
    assert "open that file before producing" in text
    assert "does not substitute" in text


def test_never_cite_an_unread_source():
    assert "Never name a file as your source unless you read it in this session" in _memory()


def test_archive_recall_by_id_then_topic_never_whole():
    # Spec 124: no per-entry pointer lines; recall goes INDEX line → the
    # archive's contents table → grep id:<id>.
    text = _memory()
    assert "[archived" not in text
    assert "contents table at the top" in text and "grep it for `id:<id>`" in text
    assert "offset/limit" in text
    assert "Never read an archive file whole" in text
    assert "PROJECT_STATE_ARCHIVE.md" in text


def test_memory_upkeep_wording_matches_the_editor():
    text = _memory()
    assert "merges duplicates at session end" not in text
    assert "automatically" in text


def test_scratch_projects_get_none_of_it():
    text = _memory(is_scratch=True)
    assert "Never read an archive file whole" not in text
    assert "source of truth" not in text


def test_no_manual_memory_pass_is_offered():
    # 2026-12-03: checkpoint_state is deleted — tidying is automatic, so
    # nothing in the prompt invites the model to ask for a pass.
    import importlib.util
    assert importlib.util.find_spec("agent_os.agent.tools.checkpoint_state") is None
    builder = PromptBuilder()
    for ctx in (_ctx(), _ctx(refresh_in_flight=True, refresh_in_flight_since_turn=3)):
        cached, semi, dynamic = builder.build(ctx)
        assert "checkpoint_state" not in cached + semi + dynamic


def test_status_line_names_the_editor():
    line = PromptBuilder()._state_checkpoint_status(_ctx(
        refresh_in_flight=True, refresh_in_flight_since_turn=3))
    assert "memory editor" in line.lower()
