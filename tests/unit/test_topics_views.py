"""What agents are shown of a project with topic pages."""
import json
import os
from types import SimpleNamespace

import pytest

from agent_os.agent import sub_agent_prompt, topic_tidy, topic_views, topics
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
    put(ws, f"topics/{name}.md",
        "\n".join(topics.header_lines(when, when)) + "\n\n" + "\n".join(notes) + "\n")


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
    topics.refresh_index(ws)
    return ws


def test_start_holds_rules_index_with_full_paths_and_status(topic_ws, tmp_path):
    prefs = tmp_path / "prefs.md"
    prefs.write_text("Answer in short sentences.\n" + "x" * 30_000, encoding="utf-8")
    parts = topic_views.collect(topic_ws, "codex", preferences_path=str(prefs))
    text = topic_views.start_text(topic_ws, parts)
    assert "Always say please." in text and "x" * 30_000 in text       # whole, never cut
    assert f"- Flying a kite. → `{topics.shown_path(topic_ws)}/orbital/topics/flying.md`" in text
    assert f"`{topics.shown_path(topic_ws)}/orbital/skills/x/SKILL.md`" in text and "`src/`" in text
    assert "Shipping the kite app." in text
    assert "Never fly in a storm" not in text                          # that is on the page
    assert "<!--" not in text


def test_an_old_file_is_shown_as_today_until_it_is_sorted(topic_ws):
    put(topic_ws, "DECISIONS.md", "# Decisions\n\n- Kites are blue.\n")
    before = topic_views.collect(topic_ws)
    text = topic_views.start_text(topic_ws, before)
    assert "- Kites are blue." in text and "being sorted" in text
    os.remove(os.path.join(topic_ws, "orbital", "DECISIONS.md"))
    after = topic_views.collect(topic_ws)
    assert not after["old"]
    assert "Now sorted into topic files" in topic_views.change_text(before, after)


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
    assert "strings.md" in text and "flying.md" not in text
    before = topic_views.collect(topic_ws)
    put(topic_ws, "instructions/user_directives.md", "- Never on Sunday.\n")
    os.remove(topics.page_path(topic_ws, "strings"))
    topics.reconcile(topic_ws)
    text = topic_views.change_text(before, topic_views.collect(topic_ws))
    assert "now reads, in full:\n- Never on Sunday." in text
    assert "No longer in the index" in text and "strings.md" in text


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
    assert topic_views.CHANGED_HEADER in third and "strings.md" in third and "flying.md" not in third
    mgr = _manager(env)                                      # Orbital restarted
    mgr._project_store._data_dir = str(tmp_path / "data")
    assert await _send(mgr, _adapter("resumed"), "fourth") == "fourth"


@pytest.mark.asyncio
async def test_a_chat_open_before_the_change_gets_the_new_instructions(topic_ws, env):  # noqa: F811
    text = await _send(_manager(env), _adapter("resumed"), "hi")
    assert topic_views.MOVED_HEADER in text and "Always say please." in text


@pytest.mark.asyncio
async def test_sent_again_after_a_long_talk(topic_ws, env, tmp_path):  # noqa: F811
    mgr, adapter = _manager(env), _adapter()
    log = tmp_path / "t.jsonl"
    log.write_text("")
    mgr._transcripts[("p1", "s1", "codex")] = SimpleNamespace(filepath=str(log))
    await _send(mgr, adapter, "one")
    log.write_text("x" * (4 * topic_views.RESEND_AFTER_TOKENS - 8))
    assert await _send(mgr, adapter, "two") == "two"
    log.write_text("x" * (4 * topic_views.RESEND_AFTER_TOKENS))
    assert topic_views.AGAIN_HEADER in await _send(mgr, adapter, "three")
    assert await _send(mgr, adapter, "four") == "four"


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


def test_worker_system_prompt_names_topics_not_the_old_files(topic_ws):
    for kw in ({}, {"pinned": True}, {"pinned": True, "background_record": True}):
        text = sub_agent_prompt.render_sub_agent_prompt(topic_ws, None, "codex", ["codex"], **kw)
        assert os.path.join("orbital", "topics") in text
        assert "project decisions to respect" not in text
        if kw:
            assert "DECISIONS.md" not in text and "LESSONS.md" not in text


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
    assert "flying.md" in joined and "Always say please" in joined
    session.append({"role": "assistant", "content": "ok"})
    put(topic_ws, "instructions/user_directives.md", "- Always say please.\n- Never on Sunday.\n")
    page(topic_ws, "strings", "Buying string", "- Forty metres.")
    put(topic_ws, "PROJECT_STATE.md", "# State\n\n- Landed.\n")
    topics.reconcile(topic_ws)
    two = _run(session, cm, "two")
    lead = [m for m in one if m["role"] == "system"]
    assert two[:len(lead)] == lead
    tail = two[-1]["content"]
    assert "strings.md" in tail and "Never on Sunday." in tail
    session.append({"role": "assistant", "content": "ok"})
    three = _run(session, cm, "three")
    assert "strings.md" not in three[-1]["content"]
    # The earlier note stays where it was sent, so the prefix is the same.
    assert "strings.md" in json.dumps(three[len(lead):-1])


def test_own_agent_starts_over_after_a_compaction(topic_ws):
    session, cm = _context(topic_ws)
    _run(session, cm, "one")
    page(topic_ws, "strings", "Buying string", "- Forty metres.")
    topics.reconcile(topic_ws)
    _run(session, cm, "two")
    cm.note_compacted()
    three = _run(session, cm, "three")
    lead = "\n".join(m["content"] for m in three if m["role"] == "system")
    assert "strings.md" in lead
    assert topic_views.CHANGED_HEADER not in json.dumps(three)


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
        assert topic_views.absolute(ln, topic_ws) in lines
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
