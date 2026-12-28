"""The end-of-round record in a project with topic pages."""
import os

import pytest

from agent_os.agent import loop, record_reply, topic_record, topics
from agent_os.agent.tools.edit import EditTool
from agent_os.agent.tools.write import WriteTool
from agent_os.daemon_v2.record_fork import memory_write_guard
from tests.unit.test_topics_views import page, put


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr(topics, "ENABLED", True)
    ws = str(tmp_path)
    put(ws, "PROJECT_STATE.md", "# State\n\n## Work\n- Building the kite.\n")
    put(ws, "INDEX.md", "# INDEX\n\n## Key files\n- `src/` — code\n")
    page(ws, "flying", "Flying a kite", "- Wind over 20 breaks the frame.\n  <!--mem id:wind created:2026-01-01-->")
    page(ws, "buying", "Buying parts")
    topics.update_state(ws, adopted="x")
    topics.refresh_index(ws)
    return ws


def text(ws, rel):
    with open(os.path.join(ws, "orbital", rel), encoding="utf-8") as f:
        return f.read()


def do(ws, form, users=(), **kw):
    record = record_reply.parse(ws, f"<orbit-record>\n{form}\n</orbit-record>")
    return record_reply.apply(ws, record, session_id="s9", agent="codex", user_texts=users, **kw)


def add(name, body):
    return f'<add path="orbital/topics/{name}.md">\n{body}\n</add>'


def test_message_names_topics_when_they_are_needed_and_the_newest_notes(ws):
    t = record_reply.build_text(ws, ["a.py"], boundary="the last turn")
    assert "orbital/topics/flying.md: Flying a kite" in t
    assert "- Wind over 20 breaks the frame.   (flying)" in t
    assert "DECISIONS" not in t and "LESSONS" not in t and "\x00" not in t
    assert "- Building the kite." in t and "<!--mem" not in t
    far = record_reply.build_text(ws, [], memory_dir="/p/orbital")
    assert "/p/orbital/topics/flying.md: Flying" in far and " orbital/" not in far.replace("\n", " ")
    tools = loop.build_worker_memory_record_text(["a.py"], workspace=ws, memory_dir="/p/orbital")
    assert "/p/orbital/topics/_tray.md" in tools and "DECISIONS" not in tools and "\x00" not in tools


def test_note_is_filed_with_its_labels_and_shows_in_the_index(ws):
    done = do(ws, add("flying", "- Never fly near a power line, it kills.\n  kind: lesson\n"
                                "  before: flying outdoors\n  also: buying, nothing-like-it\n  seen twice"))
    assert done.added == 1 and "orbital/topics/flying.md" in done.files
    b = topics.read_page(ws, "flying").notes[0]
    assert b.text == "Never fly near a power line, it kills. seen twice"
    assert {k: b.fields.get(k) for k in ("kind", "before", "also", "by", "session")} == {
        "kind": "lesson", "before": "flying outdoors", "also": "buying", "by": "codex", "session": "s9"}
    assert b.id and b.created
    assert "flying outdoors" not in text(ws, "INDEX.md")
    assert "Never fly near a power line" in text(ws, "topics/buying.md")


def test_a_topic_that_does_not_exist_and_the_old_files_mean_the_tray(ws):
    do(ws, add("rockets", "- Rockets need a licence.\n  kind: fact"))
    do(ws, '<add path="orbital/DECISIONS.md">\n## Things\n- We chose red.\n</add>')
    assert {b.text for b in topics.read_page(ws, topics.TRAY).notes} == {"Rockets need a licence.", "We chose red."}
    assert topics.topic_names(ws) == ["buying", "flying"]
    assert not os.path.exists(os.path.join(ws, "orbital", "DECISIONS.md"))
    assert "- Rockets need a licence." in text(ws, "INDEX.md")


def test_the_same_record_twice_adds_nothing(ws):
    form = add("flying", "- One fact.\n  kind: fact") + (
        '<add path="orbital/INDEX.md">\n- `docs/` — plans\n</add>'
        '<add path="orbital/PROJECT_STATE.md">\n## Work\n- Landed.\n</add>')
    do(ws, form)
    before = {r: text(ws, r) for r in ("INDEX.md", "PROJECT_STATE.md", "topics/flying.md")}
    assert do(ws, form).added == 0
    assert before == {r: text(ws, r) for r in before}
    key, _ = topics.split_index(before["INDEX.md"])
    assert "`docs/`" in key


def test_replacing_needs_the_exact_line_and_moves_it_to_history(ws):
    do(ws, add("buying", "- Wind over 30 breaks the new frame.\n  kind: fact\n  replaces: - Wind over 20 breaks the frame."))
    new = topics.read_page(ws, "buying").notes[0]
    assert new.fields["replaces"] == "wind" and "replaces" not in new.text
    old = topics.read_history(ws, "flying").notes[0]
    assert old.id == "wind" and old.fields["replaced_by"] == new.id
    done = do(ws, add("buying", "- Other.\n  kind: fact\n  replaces: something never written"))
    assert any("nothing was replaced" in n for n in done.notes)


def test_a_rule_needs_the_users_own_words(ws):
    form = '<rule covers="flying">Never fly on\nSundays</rule><rule>Always deploy</rule>'
    done = do(ws, form, users=["ok. never fly on  Sundays, please"])
    rules = text(ws, "instructions/user_directives.md")
    assert "- Never fly on Sundays (Added 20" in rules and "about flying" in rules
    assert "Always deploy" not in rules and any("Always deploy" in n for n in done.notes)
    do(ws, form, users=["never fly on Sundays"])
    assert text(ws, "instructions/user_directives.md") == rules


def test_user_texts_leaves_out_orbitals_own_messages():
    rows = [{"role": "user", "source": "daemon", "content": "a worker's result"},
            {"role": "user", "source": "user", "content": "typed"},
            {"role": "user", "content": [{"type": "text", "text": "typed to a worker"}]},
            {"role": "assistant", "source": "management", "content": "a reply"}]
    assert loop.user_texts(rows) == ["typed", "typed to a worker"]


def test_a_rule_quoted_only_in_orbitals_own_message_is_refused(ws):
    form = "<rule>Never fly on Sundays</rule>"
    row = {"role": "user", "content": "The notes say: never fly on Sundays."}
    done = do(ws, form, users=loop.user_texts([{**row, "source": "daemon"}]))
    assert any("not in the user's messages" in n for n in done.notes)
    rules = os.path.join(ws, "orbital", "instructions", "user_directives.md")
    assert not os.path.exists(rules) or "Sundays" not in text(ws, "instructions/user_directives.md")
    do(ws, form, users=loop.user_texts([{**row, "source": "user"}]))
    assert "- Never fly on Sundays (Added 20" in text(ws, "instructions/user_directives.md")


def test_a_long_note_is_sent_back_once_then_taken(ws):
    reply = "<orbit-record>" + add("flying", "- " + "word " * 500 + "\n  kind: fact") + "</orbit-record>"
    again = record_reply.ask_again(ws)(reply)
    assert "too long" in again
    assert do(ws, add("flying", "- " + "word " * 500 + "\n  kind: fact")).added == 1


def test_nothing_to_record_changes_nothing(ws):
    assert record_reply.parse(ws, "nothing to record").blocks == []


def test_agents_own_file_tools(ws):
    p = topics.page_path(ws, "flying")
    put(ws, "topics/flying.md", text(ws, "topics/flying.md").replace(
        "- Wind", "- Wind over 25 is fine.\n  kind: decision\n  before: launching\n"
                  "  replaces: - Wind over 20 breaks the frame.\n- Wind", 1))
    put(ws, "topics/_tray.md", "- A loose end\n  before: lunch\n")
    topic_record.absorb(ws)
    b, = topics.read_page(ws, "flying").notes
    assert b.fields["kind"] == "decision" and b.text == "Wind over 25 is fine."
    assert topics.read_history(ws, "flying").notes[0].id == "wind"
    t, = topics.read_page(ws, topics.TRAY).notes
    assert t.text == "A loose end before: lunch"           # no kind: it is just text
    assert b.fields["before"] == "launching" and "launching" not in text(ws, "INDEX.md")
    assert os.path.exists(p)


def test_a_forked_record_may_write_pages_but_not_make_one(ws):
    allow = memory_write_guard(ws, "codex")
    assert allow("orbital/topics/flying.md") and allow("orbital/topics/_tray.md")
    assert allow("orbital/instructions/user_directives.md")
    assert not allow("orbital/topics/new.md") and not allow("orbital/topics/history/flying.md")


def test_orbitals_write_tool_keeps_ids_and_sends_dropped_notes_to_history(ws):
    out = EditTool(ws).execute(path="orbital/topics/flying.md",
                               old_text="- Wind over 20 breaks the frame.\n",
                               new_text="- Wind over 20 breaks the frame.\n- Second\n")
    assert "success" in out.content
    notes = topics.read_page(ws, "flying").notes
    assert [b.text for b in notes] == ["Wind over 20 breaks the frame.", "Second"]
    assert notes[0].id == "wind" and notes[1].id
    WriteTool(ws).execute(path="orbital/topics/flying.md", content="\n".join(
        topics.header_lines("F", "Flying at night")) + "\n\n- Second\n")
    assert [b.id for b in topics.read_page(ws, "flying").notes] == [notes[1].id]
    assert topics.read_history(ws, "flying").notes[0].text == "Wind over 20 breaks the frame."
    assert "Flying at night" in text(ws, "INDEX.md")


# --- Orbital's own agent ----------------------------------------------------

from tests.unit.test_memory_record_turn import (  # noqa: E402
    _memory_rows, _reply, _rig, _ScriptedLLM, _tool_calls)


def _own(ws, *script):
    from pathlib import Path
    llm = _ScriptedLLM([_reply("Done."), *script])
    put(ws, "instructions/project_goals.md", "# Goals\nFly.\n")
    return llm, _rig(Path(ws), llm, seed=False)


@pytest.mark.asyncio
async def test_own_agent_records_in_its_reply(ws):
    llm, (session, tools, agent_loop) = _own(ws, _reply(
        "<orbit-record>" + add("flying", "- Kites need wind.\n  kind: fact")
        + "<rule>do the thing</rule><rule>made up</rule>"
        + '<add path="orbital/PROJECT_STATE.md">\n## Work\n- Kite built.\n</add>'
        + '<remove path="orbital/PROJECT_STATE.md">\n- Building the kite.\n</remove></orbit-record>'))
    await agent_loop.run()
    assert llm.calls == 2
    row, = _memory_rows(session)
    assert row["content"].startswith("[MEMORY] This run is ending.")
    assert topics.read_page(ws, "flying").notes[0].text == "Kites need wind."
    assert "- Kite built." in text(ws, "PROJECT_STATE.md") and "Building" not in text(ws, "PROJECT_STATE.md")
    assert "do the thing" in text(ws, "instructions/user_directives.md")
    assert "made up" not in text(ws, "instructions/user_directives.md")


@pytest.mark.asyncio
async def test_own_agent_tools_are_closed_and_it_is_asked_once_more(ws):
    llm, (session, tools, agent_loop) = _own(
        ws, _tool_calls(("c1", "edit", {"path": "orbital/topics/flying.md", "old_text": "a", "new_text": "b"})),
        _reply("I noted it."), _reply("nothing to record"))
    before = text(ws, "topics/flying.md")
    await agent_loop.run()
    assert llm.calls == 4
    assert tools.executed == [] and text(ws, "topics/flying.md") == before


def test_code_in_a_recorded_note_is_kept_whole(ws):
    done = do(ws, add("flying", "- Rebuild like this:\n  ```sh\n  rm -rf x\n\n  # then install\n  npm ci\n  ```\n"
                                "  kind: lesson\n- Next note\n\n```\n# at the margin\n- run: x\n```"))
    assert done.added == 2
    said = [topics.words(b) for b in topics.read_page(ws, "flying").notes]
    assert "Rebuild like this: ```sh rm -rf x # then install npm ci ```" in said
    assert next(b for b in topics.read_page(ws, "flying").notes if "Rebuild" in b.text).fields["kind"] == "lesson"
    assert "# at the margin" in text(ws, "topics/flying.md") and "- run: x" in text(ws, "topics/flying.md")


def test_a_page_found_empty_sends_the_note_to_the_tray(tmp_path):
    folder = tmp_path / "orbital" / "topics"
    folder.mkdir(parents=True)
    (folder / "releasing.md").write_text("", encoding="utf-8")
    added, said = topic_record.add_from_reply(
        str(tmp_path), "releasing", ["- Tag first.", "- Then publish."],
        agent="claude-code", session_id="s", attrib=None)
    assert added == 2 and "tray" in said[0]
    notes = topics.read_page(str(tmp_path), topics.TRAY).notes
    assert {topics.words(b) for b in notes} == {"Tag first.", "Then publish."}
    assert (folder / "releasing.md").read_text(encoding="utf-8") == ""
