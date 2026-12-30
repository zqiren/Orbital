"""What agents are shown of a project with topics."""
import json
import os
import shutil
from types import SimpleNamespace

import pytest

from agent_os.agent import sub_agent_prompt, topic_record, topic_tidy, topic_views, topics
from agent_os.agent.context import ContextManager
from agent_os.agent.prompt_builder import Autonomy, PromptBuilder, PromptContext
from agent_os.agent.session import Session
from tests.unit.test_worker_start_memory_dispatch import _adapter, _manager, _send, env  # noqa: F401


def put(ws, rel, text):
    p = os.path.join(ws, "orbital", rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


def page(ws, name, when, *notes):
    """A topic: its folder, with one file per note."""
    put(ws, f"topics/{name}/_topic.md", "\n".join(topics.header_lines(when, when)) + "\n")
    for i, note in enumerate(notes):
        put(ws, f"topics/{name}/n{i}.md", note + "\n")


@pytest.fixture
def topic_ws(env, monkeypatch):  # noqa: F811
    """The project of the dispatch tests, sorted into topics."""
    monkeypatch.setattr(topics, "ENABLED", True)
    ws = env.ws
    for name in ("DECISIONS.md", "LESSONS.md"):
        os.remove(os.path.join(ws, "orbital", name))
    put(ws, "INDEX.md", "# INDEX\n\n## Key files\n- `src/` — the code\n- `orbital/skills/x/SKILL.md` — a skill\n")
    put(ws, "instructions/user_directives.md", "- Always say please.\n")
    page(ws, "flying", "Flying a kite", '- Never fly in a storm.\n  <!--mem id:a before:"flying outdoors"-->')
    topics.update_state(ws, adopted="2026-12-26")
    topics.refresh(ws)
    return ws


def test_start_holds_rules_index_with_full_paths_and_status(topic_ws, tmp_path):
    prefs = tmp_path / "prefs.md"
    prefs.write_text("Answer in short sentences.\n" + "x" * 30_000, encoding="utf-8")
    parts = topic_views.collect(topic_ws, "codex", preferences_path=str(prefs))
    text = topic_views.start_text(topic_ws, parts)
    assert "Always say please." in text and "x" * 30_000 in text       # whole, never cut
    assert f"open `{topics.shown_path(topic_ws)}/orbital/topics/<name>/_list.md`" in text and "- Flying a kite. → `flying`\n" in text
    assert f"`{topics.shown_path(topic_ws)}/orbital/skills/x/SKILL.md`" in text and "`src/`" in text
    assert "Shipping the kite app." in text
    assert "Never fly in a storm" not in text                          # that is in the note
    assert "<!--" not in text


def test_an_old_file_is_shown_as_today_until_it_is_sorted(topic_ws):
    put(topic_ws, "DECISIONS.md", "# Decisions\n\n- Kites are blue.\n")
    before = topic_views.collect(topic_ws)
    text = topic_views.start_text(topic_ws, before)
    assert "- Kites are blue." in text and "being sorted" in text
    os.remove(os.path.join(topic_ws, "orbital", "DECISIONS.md"))
    after = topic_views.collect(topic_ws)
    assert not after["old"]
    assert "Now sorted into topics" in topic_views.change_text(before, after)


def test_other_agents_notes_have_one_line_until_merged(topic_ws):
    d = os.path.join(topic_ws, ".workbuddy", "memory")
    os.makedirs(d)
    for i in range(3):
        with open(os.path.join(d, f"{i}.md"), "w", encoding="utf-8") as f:
            f.write("- The string is forty metres long.\n")
    lines = [ln for ln in topic_views.index_lines(topic_ws) if "workbuddy" in ln.lower()]
    assert len(lines) == 1 and f"`{topics.shown_path(d)}`" in lines[0]
    topics.update_state(topic_ws, merged={".workbuddy/memory": {"done": True}})
    assert not [ln for ln in topic_views.index_lines(topic_ws) if "workbuddy" in ln.lower()]


def test_change_text_names_only_what_changed(topic_ws):
    before = topic_views.collect(topic_ws)
    assert topic_views.change_text(before, topic_views.collect(topic_ws)) == ""
    put(topic_ws, "PROJECT_STATE.md", "# State\n\n- Something else entirely.\n")
    assert topic_views.change_text(before, topic_views.collect(topic_ws)) == ""
    put(topic_ws, "instructions/user_directives.md", "- Always say please.\n- Never on Sunday.\n")
    page(topic_ws, "strings", "Buying string", "- Forty metres.")
    topics.reconcile(topic_ws)
    text = topic_views.change_text(before, topic_views.collect(topic_ws))
    assert "Never on Sunday." in text and "Always say please" not in text
    assert "topics/strings/_list.md" in text and "topics/flying/" not in text
    before = topic_views.collect(topic_ws)
    put(topic_ws, "instructions/user_directives.md", "- Never on Sunday.\n")
    shutil.rmtree(topics.topic_dir(topic_ws, "strings"))
    topics.reconcile(topic_ws)
    text = topic_views.change_text(before, topic_views.collect(topic_ws))
    assert "now reads, in full:\n- Never on Sunday." in text
    assert "No longer in the index" in text and "topics/strings/_list.md" in text


def test_the_block_has_one_line_per_topic_and_says_how_to_open_a_note(topic_ws):
    for i in range(14):
        page(topic_ws, f"topic-{i}", f"Doing thing {i}", *(f"- Fact {i} {n}." for n in range(20)))
    page(topic_ws, "flying", "Flying a kite", "- Never fly in a storm.", "- Say please.\n  <!--mem id:r kind:rule-->")
    topics.reconcile(topic_ws)
    lines = topic_views.index_lines(topic_ws)
    at = [ln for ln in lines if "/orbital/topics/" in ln]
    assert len(at) == 15 and all(ln.startswith("- ") and ln.endswith("/_list.md`") for ln in at)
    assert not any("_group" in ln or "Fact" in ln for ln in lines)
    text = topic_views.start_text(topic_ws, topic_views.collect(topic_ws))
    assert topic_views.HOW in text and text.index(topic_views.HOW) < text.index("- Flying a kite. → `flying`")
    assert "kind:rule" not in text and "topic file" not in text
    # What the block promises of the list it points to.
    with open(topics.page_path(topic_ws, "flying"), encoding="utf-8") as f:
        assert f.read().splitlines()[0] == "- Say please. → `n1.md`"


def test_change_text_when_a_topic_is_renamed_or_its_line_changes(topic_ws):
    before = topic_views.collect(topic_ws)
    root = topics.shown_path(topics.topics_dir(topic_ws))
    page(topic_ws, "flying", "Flying any kite")
    topics.reconcile(topic_ws)
    after = topic_views.collect(topic_ws)
    text = topic_views.change_text(before, after)
    assert f"Index lines added or changed:\n- Flying any kite. → `{root}/flying/_list.md`" in text
    assert "No longer in the index" not in text
    os.rename(topics.topic_dir(topic_ws, "flying"), topics.topic_dir(topic_ws, "kites"))
    topics.reconcile(topic_ws)
    text = topic_views.change_text(after, topic_views.collect(topic_ws))
    assert f"- Flying any kite. → `{root}/kites/_list.md`" in text
    assert f"No longer in the index: {root}/flying/_list.md" in text


def test_a_note_in_a_known_topic_changes_nothing_an_agent_was_sent(topic_ws):
    before = topic_views.collect(topic_ws)
    page(topic_ws, "flying", "Flying a kite", "- Never fly in a storm.", "- Look up.")
    topics.reconcile(topic_ws)
    assert topic_views.change_text(before, topic_views.collect(topic_ws)) == ""


# --- command-line agents ----------------------------------------------------

@pytest.mark.asyncio
async def test_worker_gets_all_once_then_only_changes_even_after_a_restart(topic_ws, env, tmp_path):  # noqa: F811
    mgr, adapter = _manager(env), _adapter()
    mgr._project_store._data_dir = str(tmp_path / "data")
    first = await _send(mgr, adapter, "hello")
    assert topic_views.HEADER in first and first.endswith("hello")
    assert await _send(mgr, adapter, "again") == "again"
    page(topic_ws, "strings", "Buying string", "- Forty metres.")
    topics.reconcile(topic_ws)
    third = await _send(mgr, adapter, "third")
    assert topic_views.CHANGED_HEADER in third and "topics/strings/_list.md" in third and "topics/flying/" not in third
    mgr = _manager(env)                                      # Orbital restarted
    mgr._project_store._data_dir = str(tmp_path / "data")
    assert await _send(mgr, _adapter("resumed"), "fourth") == "fourth"


@pytest.mark.asyncio
async def test_a_chat_open_before_the_change_gets_the_new_instructions(topic_ws, env):  # noqa: F811
    text = await _send(_manager(env), _adapter("resumed"), "hi")
    assert topic_views.MOVED_HEADER in text and "Always say please." in text


@pytest.mark.asyncio
async def test_never_sent_again_however_long_the_talk(topic_ws, env, tmp_path):  # noqa: F811
    mgr, adapter = _manager(env), _adapter()
    log = tmp_path / "t.jsonl"
    log.write_text("")
    mgr._transcripts[("p1", "s1", "codex")] = SimpleNamespace(filepath=str(log))
    await _send(mgr, adapter, "one")
    for size in (500_000, 5_000_000):
        log.write_text("x" * size)
        assert await _send(mgr, adapter, "two") == "two"


@pytest.mark.asyncio
async def test_a_failed_send_leaves_the_memory_due(topic_ws, env):  # noqa: F811
    mgr, adapter = _manager(env), _adapter()
    mgr._dispatch_async.side_effect = RuntimeError("down")
    with pytest.raises(RuntimeError):
        await _send(mgr, adapter, "one")
    mgr._dispatch_async.side_effect = None
    assert topic_views.HEADER in await _send(mgr, adapter, "two")


@pytest.mark.asyncio
async def test_a_command_sent_alone_and_a_broken_view_do_not_stop_anything(topic_ws, env, monkeypatch):  # noqa: F811
    mgr, adapter = _manager(env), _adapter()
    assert await _send(mgr, adapter, "/compact") == "/compact"
    assert topic_views.HEADER in await _send(mgr, adapter, "go")

    def broken(*a, **k):
        raise OSError("disk")
    monkeypatch.setattr(topic_views, "for_worker", broken)
    assert await _send(_manager(env), _adapter(), "still goes") == "still goes"


@pytest.mark.asyncio
async def test_dispatched_workers_get_it_and_daemon_turns_do_not(topic_ws, env):  # noqa: F811
    mgr, adapter = _manager(env), _adapter()
    assert await _send(mgr, adapter, "record", daemon_turn=True) == "record"
    assert topic_views.HEADER in await _send(mgr, adapter, "do", initiator="management_agent")


def test_working_rules_name_topics_not_the_old_files(topic_ws):
    for kw in ({}, {"pinned": True}, {"pinned": True, "background_record": True}):
        text = sub_agent_prompt.render_sub_agent_prompt(topic_ws, None, "codex", ["codex"], **kw)
        assert os.path.join("orbital", "topics") in text
        assert "project decisions to respect" not in text
        assert "topic file" not in text and "open a topic's list BEFORE" in text
        if kw:
            assert "DECISIONS.md" not in text and "LESSONS.md" not in text
            assert "Make a new topic only when none fits" in text and "edit a _list.md" in text


# --- Orbital's own agent ----------------------------------------------------

def _context(ws):
    session = Session.new("own", ws)
    ctx = PromptContext(workspace=ws, model="m", autonomy=Autonomy.HANDS_OFF, enabled_agents=[],
                        tool_names=[], os_type="macos", datetime_now="now", context_usage_pct=0.0)
    return session, ContextManager(session, PromptBuilder(ws), ctx)


def _run(session, cm, text):
    session.append({"role": "user", "content": text})
    cm.begin_run()
    return cm.prepare()


def test_own_agent_start_never_changes_and_changes_ride_the_next_message(topic_ws):
    session, cm = _context(topic_ws)
    one = _run(session, cm, "one")
    joined = json.dumps(one)
    assert "`flying`" in joined and "Always say please" in joined
    session.append({"role": "assistant", "content": "ok"})
    put(topic_ws, "instructions/user_directives.md", "- Always say please.\n- Never on Sunday.\n")
    page(topic_ws, "strings", "Buying string", "- Forty metres.")
    put(topic_ws, "PROJECT_STATE.md", "# State\n\n- Landed.\n")
    topics.reconcile(topic_ws)
    two = _run(session, cm, "two")
    lead = [m for m in one if m["role"] == "system"]
    assert two[:len(lead)] == lead
    tail = two[-1]["content"]
    assert "topics/strings/_list.md" in tail and "Never on Sunday." in tail
    session.append({"role": "assistant", "content": "ok"})
    three = _run(session, cm, "three")
    assert "topics/strings/_list.md" not in three[-1]["content"]
    # The earlier note stays where it was sent, so the prefix is the same.
    assert "topics/strings/_list.md" in json.dumps(three[len(lead):-1])


@pytest.mark.parametrize("asked", [True, False])
def test_own_agent_holds_the_recording_rules_in_its_start_row_when_its_runs_are_recorded(topic_ws, asked):
    from unittest.mock import MagicMock
    from agent_os.agent.loop import AgentLoop
    session, cm = _context(topic_ws)
    AgentLoop(session=session, provider=MagicMock(), tool_registry=MagicMock(), context_manager=cm,
              memory_record_enabled=asked)
    row, = [m["content"] for m in _run(session, cm, "one") if topic_views.HEADER in str(m["content"])]
    rules = topic_record.recording(topic_ws, reply=True)
    assert row.count(rules) == asked and row.count("## Recording") == asked
    assert "Recording" not in _run(session, cm, "two")[-1]["content"]


def test_own_agent_starts_over_after_a_compaction(topic_ws):
    session, cm = _context(topic_ws)
    _run(session, cm, "one")
    page(topic_ws, "strings", "Buying string", "- Forty metres.")
    topics.reconcile(topic_ws)
    _run(session, cm, "two")
    cm.note_compacted()
    three = _run(session, cm, "three")
    lead = "\n".join(m["content"] for m in three if m["role"] == "system")
    assert "→ `strings`" in lead
    assert topic_views.CHANGED_HEADER not in json.dumps(three)


def test_own_agents_rules_describe_topic_folders(topic_ws):
    session, cm = _context(topic_ws)
    text = "\n".join(m["content"] for m in _run(session, cm, "one") if m["role"] == "system")
    assert "A topic is a folder" in text and "every list (_list.md, _list-<part>.md); never edit those" in text
    assert "write it as a new\n    file in that topic's folder" in text
    assert "topic file" not in text and "one file per topic" not in text


def test_a_project_not_changed_yet_keeps_todays_view(topic_ws):
    os.remove(os.path.join(topic_ws, "orbital", topics.STATE_FILENAME))
    session, cm = _context(topic_ws)
    assert "[PROJECT_STATE.md — snapshot" in json.dumps(_run(session, cm, "one"), ensure_ascii=False)


@pytest.mark.parametrize("raw", ["# 索引\n- `a/` — 中文\n- `web/` - plain\n".encode("gbk"),
                                 "# INDEX\n- `web/` - plain\n".encode("utf-16")])
def test_an_index_that_is_not_utf8_hides_no_topic_and_is_left_alone(topic_ws, raw):
    path = topics.index_path(topic_ws)
    with open(path, encoding="utf-8") as f:
        want = [ln for ln in topics.split_index(f.read())[1] if ln.strip()]
    assert any("topics/" in ln for ln in want)
    with open(path, "wb") as f:
        f.write(raw)
    topics.reconcile(topic_ws)
    with open(path, "rb") as f:
        assert f.read() == raw
    lines = topic_views.index_lines(topic_ws)
    for ln in want:
        assert topics.absolute(ln, topic_ws) in lines
    assert not any("\ufffd" in ln or "\0" in ln for ln in lines)
    text = topic_views.start_text(topic_ws, topic_views.collect(topic_ws))
    assert "topics/" in text
    assert topic_tidy._key_lines(topic_ws) == []
    if raw[:2] not in (b"\xff\xfe", b"\xfe\xff"):
        assert "- `web/` - plain" in lines


@pytest.mark.parametrize("pinned", [True, False])
def test_an_agent_is_told_of_one_shared_memory_and_none_of_its_own(topic_ws, pinned):
    from agent_os.agent.sub_agent_prompt import render_sub_agent_prompt
    put(topic_ws, "sub_agents/pi/MEMORY.md", "- mine\n")
    text = render_sub_agent_prompt(workspace=topic_ws, agent_slug="claude-code", namespace="p",
                                   enabled_sub_agents=["claude-code", "pi"], pinned=pinned)
    assert "one memory of this project" in text
    assert "MEMORY.md" not in text and "your own long-term memory" not in text
    assert topic_views.ONE_MEMORY in topic_views.start_text(topic_ws, topic_views.collect(topic_ws, "codex"))
