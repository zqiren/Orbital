"""The end-of-round record in a project with topics."""
import ntpath
import os

import pytest

from agent_os.agent import loop, record_reply, topic_record, topics
from agent_os.agent.supervisor import on_block
from agent_os.agent.tools.edit import EditTool
from agent_os.agent.tools.write import WriteTool
from agent_os.daemon_v2.record_fork import memory_write_guard


def put(ws, rel, text):
    p = os.path.join(ws, "orbital", rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


def notes(ws, name):
    return topics.read_page(ws, name).notes


def files(ws):
    """Every file under orbital/topics with its text."""
    root = os.path.join(ws, "orbital", "topics")
    return {os.path.relpath(os.path.join(d, n), root).replace(os.sep, "/"): open(os.path.join(d, n), encoding="utf-8").read()
            for d, _s, names in os.walk(root) for n in names}


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr(topics, "ENABLED", True)
    ws = str(tmp_path)
    put(ws, "PROJECT_STATE.md", "# State\n\n## Work\n- Building the kite.\n")
    put(ws, "INDEX.md", "# INDEX\n\n## Key files\n- `src/` — code\n")
    topics.add_notes(ws, "flying", [topics.make_note("Wind over 20 breaks the frame.", id="wind", created="2026-01-01")],
                     when="Before flying a kite")
    topics.add_notes(ws, "buying", [topics.make_note("The shop closes at six.", id="shop", created="2026-01-01")],
                     when="Before buying parts")
    topics.update_state(ws, adopted="x")
    topics.refresh(ws)
    return ws


def text(ws, rel):
    with open(os.path.join(ws, "orbital", rel), encoding="utf-8") as f:
        return f.read()


def do(ws, form, users=(), **kw):
    record = record_reply.parse(ws, f"<orbit-record>\n{form}\n</orbit-record>")
    return record_reply.apply(ws, record, session_id="s9", agent="codex", user_texts=users, **kw)


def add(name, body, when=""):
    return f'<add path="orbital/topics/{name}/"' + (f' when="{when}"' if when else "") + f">\n{body}\n</add>"


def requests(ws, **kw):
    """The record request in its three forms."""
    return {"reply": record_reply.build_text(ws, ["a.py"], **kw),
            "tools": loop.build_worker_memory_record_text(["a.py"], workspace=ws, **kw),
            "own": loop.build_topic_record_text(ws, ["a.py"], [])}


def test_no_form_of_the_request_carries_the_topics_or_their_notes(ws):
    sizes = {k: len(t) for k, t in requests(ws).items()}
    for i in range(30):
        topics.add_notes(ws, f"subject-{i}", [topics.make_note(f"Fact number {i}.")], when=f"Before job {i}")
    topics.reconcile(ws)
    for form, t in requests(ws).items():
        assert len(t) == sizes[form], form
        for held in ("flying", "buying", "subject-", "Wind over 20", "Fact number", "Before job"):
            assert held not in t, (form, held)


def section(ws, form):
    return topic_record.recording(ws, reply=form == "reply")


def test_the_rules_say_what_a_note_is_and_where_it_goes_and_the_request_names_them(ws):
    root = topics.shown_path(ws)                                 # with "/" on Windows too
    for form in ("reply", "tools"):
        t = section(ws, form)
        assert t.startswith("## Recording\n"), form
        assert "Usually not; then write nothing." in t and "One fact per note, with its reason." in t, form
        assert "If no topic fits, make a new one" in t and "Never a line for a name" in t or form == "tools", form
        assert "DECISIONS" not in t and "LESSONS" not in t and "\x00" not in t and "{" not in t, form
        assert f"{root}/orbital/topics/<" in t                   # absolute: a worktree has no orbital/
        assert " orbital/" not in t.replace("\n", " ") and '"orbital/' not in t, form
    assert f'<add path="{root}/orbital/topics/<a new topic>/" when="Before ' in section(ws, "reply")
    assert ("Status: add the lines that are true now. To take out or replace an entry, name it by its `id:` when "
            "this message shows one, else quote the whole entry with its indented lines. Give again the lines that "
            "still hold.") in section(ws, "reply").replace("\n", " ")
    assert "_topic.md" in section(ws, "tools") and "Never edit a _list.md" in section(ws, "tools")
    assert "<orbit-record>" not in section(ws, "tools") and "_list.md" not in section(ws, "reply")
    for form, t in requests(ws).items():
        assert 'by the "Recording" rules' in t and t.endswith("or reply exactly: nothing to record"), form
        assert "One fact per note" not in t and "Building the kite" not in t, form


FILES = [f"src/part{i}/module_{i}.py" for i in range(10)]
LINE = 'This turn began with the user\'s message that starts: "please fix the kite". Everything before it is already recorded.'


def tokens(t):
    return len(t) / 4


def test_the_request_in_full(ws):
    from agent_os.agent.record_files import RecordFiles
    files = RecordFiles(entries=[("src/a.py", "modified"), ("tests/test_a.py", "created")])
    head = ("[Orbital memory] Your last turn is ending. Files this turn changed: src/a.py (modified), "
            f"tests/test_a.py (created).\n{LINE}\nRecord what lasts by the \"Recording\" rules. ")
    assert record_reply.build_text(ws, [], record_files=files, boundary=LINE) == head + (
        "Tools are closed: answer in the <orbit-record> form, or reply exactly: nothing to record")
    assert loop.build_worker_memory_record_text([], record_files=files, boundary=LINE, workspace=ws) == head + (
        "Edit the files, or reply exactly: nothing to record")


def test_the_request_keeps_its_size_however_much_the_project_holds(ws):
    before = {k: len(t) for k, t in requests(ws).items()}
    for size in (200, 20_000):
        put(ws, "PROJECT_STATE.md", "## Work\n" + "- A line of about ten tokens in all, or so.\n" * (size // 11))
        assert {k: len(t) for k, t in requests(ws).items()} == before
    for form in ("reply", "tools"):
        build = record_reply.build_text if form == "reply" else (
            lambda ws, f, **kw: loop.build_worker_memory_record_text(f, workspace=ws, **kw))
        plain = build(ws, FILES, boundary=LINE)
        assert tokens(plain) < 250, form
        from types import SimpleNamespace
        notes = SimpleNamespace(dead=[("- `old/` — gone", ["old/"])], places=["src/part1/"], fill_from=1)
        full = build(ws, FILES, boundary=LINE, goals_missing=True, index_notes=notes)
        assert "the Recording rules" in full and "INDEX rule" not in full
        print(form, "ten files", tokens(plain), "with goals and index notes", tokens(full))


# --- the chat's own status entries, and taking one out -----------------------

def state(body):
    return f'<add path="orbital/PROJECT_STATE.md">\n## Work\n{body}\n</add>'


def gone(body):
    return f'<remove path="orbital/PROJECT_STATE.md">\n{body}\n</remove>'


def test_the_next_request_of_a_chat_shows_the_two_newest_entries_it_wrote(ws):
    put(ws, "instructions/project_goals.md", "# Goals\nFly.\n")
    do(ws, state("- Tail is sewn.\n- Frame is glued.\n- Spec 235 is being written\n  next: review\n    by Ann"))
    ids = {b.text: b.id for b in topics._notes_in(text(ws, "PROJECT_STATE.md"))[2]}
    shown = record_reply.build_text(ws, ["a.py"], session_id="s9")
    assert (f"Status entries this chat wrote:\n- id:{ids['Frame is glued.']} Frame is glued.\n"
            f"- id:{ids['Spec 235 is being written next: review by Ann']} Spec 235 is being written\n"
            "  next: review\n    by Ann\nRecord what lasts") in shown
    assert "Tail is sewn" not in shown and "Building the kite" not in shown
    assert shown.replace("Your last turn is ending.", loop._MEMORY_RECORD_OPENING["run_end"][9:]).replace(
        "[Orbital memory]", "[MEMORY]") == loop.build_topic_record_text(ws, ["a.py"], [], session_id="s9")
    for other in (record_reply.build_text(ws, ["a.py"], session_id="s1"),
                  loop.build_worker_memory_record_text(["a.py"], workspace=ws)):
        assert "Status entries" not in other


def test_the_label_leaves_with_the_entry_and_stays_through_other_writes(ws):
    do(ws, state("- Mine.\n  detail"))
    record_reply.apply(ws, record_reply.parse(ws, f"<orbit-record>{state('- Theirs.')}</orbit-record>"),
                       session_id="s2", agent="pi")
    mine = record_reply.build_text(ws, [], session_id="s9")
    assert "Mine.\n  detail\n" in mine and "Theirs." not in mine
    ident = mine.split("- id:")[1].split(" ")[0]
    assert do(ws, gone(f"- id:{ident}")).removed == 1
    # The kite line stood there without an id: this chat did not write it.
    assert "Status entries" not in record_reply.build_text(ws, [], session_id="s9")
    assert "- Building the kite." in text(ws, "PROJECT_STATE.md")
    assert "- Theirs." in text(ws, "PROJECT_STATE.md") and "Mine." not in text(ws, "PROJECT_STATE.md")


ENTRY = "# State\n\n## Work\n- Building the kite.\n  <!--mem id:abc123 created:2026-01-01-->\n  next: paint\n" \
        "    in red\n  then: fly\n- Buying string.\n  <!--mem id:def456 created:2026-01-01-->\n"


@pytest.mark.parametrize("said", [
    "- id:abc123", "id:abc123", "- `id:abc123`", "- id:abc123 Building the kite.",
    "- id:abc123 Building the kite.\n  next: paint", "- Building the kite.\n  next: paint\n    in red\n  then: fly"])
def test_an_entry_leaves_by_its_id_or_quoted_whole(ws, said):
    put(ws, "PROJECT_STATE.md", ENTRY)
    done = do(ws, gone(said))
    left = text(ws, "PROJECT_STATE.md")
    assert done.removed == 1 and done.notes == [] and "- Buying string." in left
    assert not any(x in left for x in ("abc123", "Building", "paint", "in red", "then"))


@pytest.mark.parametrize("said", [
    "- Building the kite.", "- Building the kite.\n  next: paint", "- Building the kite", "- Building the…",
    "- id:abc", "- id:nope Building the kite.", "- next: paint", "- Buying string.\n  a detail it does not have"])
def test_a_part_of_an_entry_takes_nothing_out_and_is_said(ws, said):
    put(ws, "PROJECT_STATE.md", ENTRY)
    done = do(ws, gone(said))
    assert done.removed == 0 and len(done.notes) == 1 and text(ws, "PROJECT_STATE.md") == ENTRY


def test_an_entry_without_details_and_one_detail_line_leave_by_their_words(ws):
    put(ws, "PROJECT_STATE.md", ENTRY)
    assert do(ws, gone("- Buying string.\n- then: fly")).removed == 2
    left = text(ws, "PROJECT_STATE.md")
    assert "Buying" not in left and "then: fly" not in left
    assert "- Building the kite." in left and "  next: paint\n    in red" in left
    assert do(ws, gone("  next: paint\n    in red")).removed == 1
    assert "paint" not in text(ws, "PROJECT_STATE.md") and "- Building the kite." in text(ws, "PROJECT_STATE.md")


def test_an_automation_sees_its_earlier_entries_whole_so_it_can_replace_them(ws):
    put(ws, "PROJECT_STATE.md", ENTRY.replace("id:abc123", "id:abc123 trigger:t1 session:s9"))
    shown = loop.build_topic_record_text(ws, [], [], trigger_id="t1", session_id="s9")
    assert shown.count("- id:abc123 Building the kite.\n  next: paint\n    in red\n  then: fly") == 1
    assert "Status entries" not in shown and "Buying string" not in shown


# --- who holds the rules -----------------------------------------------------

def test_a_useless_first_reply_is_answered_with_the_rules(ws):
    again = record_reply.ask_again(ws)
    asked = again("I did it.")
    assert asked.startswith("[Orbital memory] ") and section(ws, "reply") in asked
    assert again("nothing to record") is None


from tests.unit import test_record_fork_224 as forks  # noqa: E402


async def _rounds(mgr, session, tmp_path, *turns):
    """Each turn: ``(what the user wrote, the reply, the tools)``."""
    import asyncio
    path = tmp_path / "t.jsonl"
    for i, (said, reply, tools) in enumerate(turns, 1):
        forks._write_transcript(str(path) + ".new", [(f"d{i}", tools)])
        with open(str(path) + ".new", encoding="utf-8") as f:
            rows = [ln.replace('"content": "done"', f'"content": "{reply}"') for ln in f
                    if reply or '"response"' not in ln]
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(rows if reply or tools else [])          # its boundary comes later
        session.append({"role": "user", "content": said, "source": "user", "target": forks.HANDLE})
        session.append(forks._marker(f"d{i}", said))
        await mgr.inject_system_message(
            forks.PROJECT, "[Sub-agent] claude-code completed.", session_id=forks.SID,
            meta={"event": "sub_agent_terminal", "kind": "completed", "handle": forks.HANDLE,
                  "display_content": "[Sub-agent] claude-code completed.", "reply": reply or "(no output)",
                  "suppress_wake": True})
        for _ in range(200):
            await asyncio.sleep(0.01)
            if not mgr._background_tasks:
                break


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """A pinned worker's chat in a project with topics, recorded on a fork."""
    from unittest.mock import MagicMock
    from agent_os.agent import topic_views
    monkeypatch.setattr(topics, "ENABLED", True)
    mgr, sub, session, folder, store = forks._rig(tmp_path)
    topics.update_state(str(folder), adopted="x")
    views = topic_views.SentViews(str(tmp_path / "data"))
    sub._sent_views = MagicMock(return_value=views)
    mgr.topic_upkeep = MagicMock()
    sub.run_record_fork.return_value.reply = "nothing to record"
    return mgr, sub, session, str(folder), store, views


def _hold(views, ws, reply):
    from agent_os.agent.sub_agent_prompt import render_sub_agent_prompt
    views.put((forks.PROJECT, forks.SID, forks.HANDLE), {"working": render_sub_agent_prompt(
        ws, None, forks.HANDLE, [forks.HANDLE], pinned=True, background_record=reply)})


@pytest.mark.asyncio
@pytest.mark.parametrize("holds", [True, False])
@pytest.mark.parametrize("fork", [True, False])
async def test_the_rules_go_with_the_request_only_when_the_thread_was_not_sent_that_form(
        chat, tmp_path, holds, fork):
    mgr, sub, session, ws, store, views = chat
    if holds:
        _hold(views, ws, reply=True)
    if not fork:
        store.set_fork_off(forks.record_fork.session_key(forks.PROJECT, forks.SID, forks.HANDLE), "x")
    await _rounds(mgr, session, tmp_path, ("ok", "Done.", []))
    asked = (sub.run_record_fork.call_args.args[3] if fork else sub.send.call_args.args[2])
    assert asked.startswith("[Orbital memory] ")
    # After a failed fork the thread holds the reply form and needs the other one.
    assert (section(ws, "reply" if fork else "tools") in asked) is not (holds and fork)
    assert ("## Recording" in asked) is not (holds and fork)


@pytest.mark.asyncio
@pytest.mark.parametrize("turn,asked", [
    (("/compact", "", []), False), (("", "(no response)", []), False),
    (("ok", "", []), True), (("never deploy on a Friday", "Got it", []), True),
    (("/compact keep the kite", "", []), True), (("/compact", "Compacted.", []), True),
    (("", "", [{"tool_name": "Bash", "arguments": {"command": "ls"}}]), True)])
async def test_an_empty_round_is_not_asked_about(chat, tmp_path, turn, asked):
    mgr, sub, session, ws, store, views = chat
    await _rounds(mgr, session, tmp_path, ("fix it", "Done.", []), turn)
    assert sub.run_record_fork.await_count == 1 + asked
    if not asked:
        mgr.topic_upkeep.assert_called()
        key = forks.record_fork.session_key(forks.PROJECT, forks.SID, forks.HANDLE)
        assert store.session_state(key)["recorded_through"] == "d1"


@pytest.mark.asyncio
async def test_an_empty_round_is_asked_about_without_goals_or_when_its_turns_cannot_be_read(chat, tmp_path):
    mgr, sub, session, ws, store, views = chat
    sub._transcripts = {}
    await _rounds(mgr, session, tmp_path, ("/compact", "", []))
    assert sub.run_record_fork.await_count == 1
    os.remove(os.path.join(ws, "orbital", "instructions", "project_goals.md"))
    await _rounds(mgr, session, tmp_path, ("/compact", "", []))
    assert sub.run_record_fork.await_count == 2


@pytest.mark.asyncio
async def test_a_message_that_waited_behind_the_last_record_counts_as_words(chat, tmp_path):
    mgr, sub, session, ws, store, views = chat
    session.append({"role": "user", "content": "never deploy on a Friday", "source": "user",
                    "target": forks.HANDLE})
    session.append(forks._marker("r0", "[Orbital memory] …", record=True))
    real = session.append
    session.append = lambda row: None if row.get("role") == "user" else real(row)   # it stands above
    await _rounds(mgr, session, tmp_path, ("never deploy on a Friday", "", []))
    assert sub.run_record_fork.await_count == 1


def test_note_is_filed_with_its_labels_and_shows_in_the_lists(ws):
    done = do(ws, add("flying", "- Never fly near a power line, it kills.\n  kind: lesson\n"
                                "  before: flying outdoors\n  also: buying, nothing-like-it\n  seen twice"))
    assert done.added == 1 and "orbital/topics/flying/_list.md" in done.files
    b = notes(ws, "flying")[0]
    assert b.text == "Never fly near a power line, it kills. seen twice"
    assert {k: b.fields.get(k) for k in ("kind", "before", "also", "by", "session")} == {
        "kind": "lesson", "before": "flying outdoors", "also": "buying", "by": "codex", "session": "s9"}
    assert b.id and b.created
    assert "power line" not in text(ws, "INDEX.md")
    assert "- Never fly near a power line" in text(ws, "topics/flying/_list.md")
    assert "Never fly near a power line" in text(ws, "topics/buying/_list.md")


@pytest.mark.parametrize("path", [
    "orbital/topics/flying", "orbital/topics/flying/", "orbital/topics/Flying/", "orbital/topics/flying/_list.md",
    "orbital/topics/flying/some-note.md", "{ws}/orbital/topics/flying/", "{ws}/orbital/topics/flying/_list.md"])
def test_every_way_to_name_an_existing_topic(ws, path):
    do(ws, f'<add path="{path.format(ws=ws)}" when="Before something else">\n- Kites need wind.\n  kind: fact\n</add>')
    assert "Kites need wind." in [b.text for b in notes(ws, "flying")]
    assert topics.topic_names(ws) == ["buying", "flying"]
    assert topics.read_page(ws, "flying").when == "Before flying a kite"


@pytest.mark.parametrize("path", ["orbital/topics/", "orbital/topics/a/b/c.md", "orbital/topics/history/flying.md",
                                  "orbital/topics/../x/", "orbital/other/flying/", "topics-of-mine/flying/"])
def test_a_path_that_names_no_topic_is_skipped_and_said(ws, path):
    before = files(ws)
    record = record_reply.parse(ws, f'<orbit-record><add path="{path}" when="Before x">\n- A.\n</add></orbit-record>')
    assert record is None and files(ws) == before


def test_windows_spellings_of_a_topic_folder(monkeypatch):
    monkeypatch.setattr(record_reply, "_PATH", ntpath)
    ws = "C:\\proj"
    for path in ("orbital\\topics\\flying\\", "C:\\proj\\orbital\\topics\\flying\\_list.md",
                 "C:/proj/orbital/topics/flying/", "/c/proj/orbital/topics/flying/"):
        assert record_reply._topic_target(ws, path) == "flying", path


def test_a_new_topic_is_made_by_its_when_line(ws):
    done = do(ws, add("Kite Repairs", "- Glue needs a day to dry.\n  kind: fact", 'Before "quick" repairs')
              + add("Kite Repairs", "- Tape tears.\n  kind: fact"))
    assert done.added == 2 and "orbital/topics/kite-repairs/_list.md" in done.files
    page = topics.read_page(ws, "kite-repairs")
    assert page.when == 'Before "quick" repairs' and page.title == "Kite Repairs"
    assert {b.text for b in page.notes} == {"Glue needs a day to dry.", "Tape tears."}
    assert '- Before "quick" repairs. → `orbital/topics/kite-repairs/_list.md`' in text(ws, "INDEX.md")
    assert notes(ws, topics.TRAY) == []


@pytest.mark.parametrize("said", ["放风筝", "history", "CON", "up!"])
def test_the_name_of_a_new_topic_is_made_safe_and_found_again(ws, said):
    do(ws, add(said, "- One.\n  kind: fact", "Before that") + add(said, "- Two.\n  kind: fact"))
    do(ws, add(said, "- Three.\n  kind: fact", "Before that, in other words"))
    name, = set(topics.topic_names(ws)) - {"flying", "buying"}
    page = topics.read_page(ws, name)
    assert topics.valid_name(name) and page.title == said and page.when == "Before that"
    assert {b.text for b in page.notes} == {"One.", "Two.", "Three."}
    assert notes(ws, topics.TRAY) == [] and topics._history_names(ws) == []


def test_a_new_topic_whose_only_note_the_project_has_is_not_made(ws):
    done = do(ws, add("storms", "- Wind over 20 breaks the frame.\n  kind: fact", "Before a storm"))
    assert done.added == 0 and topics.topic_names(ws) == ["buying", "flying"]


@pytest.mark.parametrize("name", ["flying", "buying"])
def test_a_note_the_project_has_is_not_added_again(ws, name):
    before = files(ws)
    assert do(ws, add(name, "- Wind over 20  breaks the frame.\n  kind: lesson\n  before: flying")).added == 0
    assert files(ws) == before


@pytest.mark.parametrize("said,folder", [("发布流程", "topic-a6f3bf"), ("Kite Repairs", "kite-repairs"), ("storms", "storms")])
@pytest.mark.parametrize("later", [True, False])
def test_also_names_a_topic_as_the_agent_named_it_even_one_made_later(ws, said, folder, later):
    made = add(said, "- Glue dries slowly.\n  kind: fact", "Before that")
    noted = add("flying", f"- Look at the sky.\n  kind: fact\n  also: buying, {said}")
    do(ws, noted + made if later else made + noted)
    assert next(b for b in notes(ws, "flying") if "sky" in b.text).fields["also"] == f"buying,{folder}"
    assert "- Look at the sky." in text(ws, f"topics/{folder}/_list.md")


@pytest.mark.parametrize("attrs", ['when="Before a\n  long  flight" path="orbital/topics/trips/"',
                                   'path="orbital/topics/trips/" when="Before a\nlong flight"',
                                   "when='Before a long flight'\n path='orbital/topics/trips/'"])
def test_when_may_stand_before_path_and_break_over_lines(ws, attrs):
    done = do(ws, f"<add {attrs}>\n- Pack string.\n  kind: fact\n</add>" + add("flying", "- Two.\n  kind: fact"))
    assert done.notes == [] and topics.read_page(ws, "trips").when == "Before a long flight"


def test_a_when_that_does_not_end_takes_no_other_block_with_it(ws):
    record = record_reply.parse(ws, '<orbit-record><add path="orbital/topics/trips/" when="Before a flight>\n- One.\n</add>'
                                    + add("flying", "- Two.", "Before it") + "</orbit-record>")
    assert [(b.topic, b.lines) for b in record.blocks] == [("flying", ["- Two."])] and len(record.skipped) == 1


def test_an_unknown_topic_without_a_when_line_and_the_old_files_mean_the_tray(ws):
    do(ws, add("rockets", "- Rockets need a licence.\n  kind: fact"))
    do(ws, '<add path="orbital/DECISIONS.md">\n## Things\n- We chose red.\n</add>')
    assert {b.text for b in notes(ws, topics.TRAY)} == {"Rockets need a licence.", "We chose red."}
    assert topics.topic_names(ws) == ["buying", "flying"]
    assert not os.path.exists(os.path.join(ws, "orbital", "DECISIONS.md"))
    assert "- Rockets need a licence." in text(ws, "INDEX.md")


def test_the_same_record_twice_adds_nothing(ws):
    form = add("flying", "- One fact.\n  kind: fact") + add("Kite Repairs", "- Two.\n  kind: fact", "Before repairs") + (
        '<add path="orbital/INDEX.md">\n- `docs/` — plans\n</add>'
        '<add path="orbital/PROJECT_STATE.md">\n## Work\n- Landed.\n</add>')
    do(ws, form)
    before = {r: text(ws, r) for r in ("INDEX.md", "PROJECT_STATE.md")}
    held = files(ws)
    assert do(ws, form).added == 0
    assert before == {r: text(ws, r) for r in before} and files(ws) == held
    key, _ = topics.split_index(before["INDEX.md"])
    assert "`docs/`" in key


def test_replacing_needs_the_exact_line_and_moves_it_to_history(ws):
    do(ws, add("buying", "- Wind over 30 breaks the new frame.\n  kind: fact\n  replaces: - Wind over 20 breaks the frame."))
    new = next(b for b in notes(ws, "buying") if b.id != "shop")
    assert new.fields["replaces"] == "wind" and "replaces" not in new.text
    old = topics.read_history(ws, "flying").notes[0]
    assert old.id == "wind" and old.fields["replaced_by"] == new.id
    done = do(ws, add("buying", "- Other.\n  kind: fact\n  replaces: something never written"))
    assert any("nothing was replaced" in n for n in done.notes)


@pytest.mark.parametrize("arrow", [True, False])
@pytest.mark.parametrize("rule", [True, False])
def test_an_older_note_can_be_named_by_its_line_in_the_list(ws, arrow, rule):
    long = "Never tag a release before " + "every platform is green and " * 8 + "the notes are read"
    topics.add_notes(ws, "flying", [topics.make_note(long, id="long", **({"kind": "rule"} if rule else {}))])
    line, = [ln for ln in text(ws, "topics/flying/_list.md").split("\n") if "Never tag" in ln]
    assert rule or "… →" in line
    kind = "rule" if rule else "fact"
    done = do(ws, add("buying", f"- Tag at any time.\n  kind: {kind}\n  replaces: "
                                + (line if arrow else line.split(" → ")[0])), users=["Tag at any time."])
    assert done.notes == [] and [b.id for b in topics.read_history(ws, "flying").notes] == ["long"]


@pytest.mark.parametrize("said", ["- Never tag it when… → `a.md`", "- Never tag it on…", "…"])
def test_a_cut_line_that_fits_no_note_or_two_replaces_nothing(ws, said):
    topics.add_notes(ws, "flying", [topics.make_note("Never tag it on Friday."), topics.make_note("Never tag it on Sunday.")])
    done = do(ws, add("buying", f"- Other.\n  kind: fact\n  replaces: {said}"))
    assert any("nothing was replaced" in n for n in done.notes) and topics._history_names(ws) == []


def take_out(line, name="flying"):
    return f'<remove path="orbital/topics/{name}/">\n{line}\n</remove>'


def test_the_reply_form_can_take_out_a_wrong_note_and_the_tools_form_cannot(ws):
    root = topics.shown_path(ws)
    assert f'<remove path="{root}/orbital/topics/<topic>/">' in section(ws, "reply")
    assert "take it out with a remove block" in section(ws, "reply")
    assert "remove" not in section(ws, "tools")


@pytest.mark.parametrize("line", ["- Wind over 20 breaks the frame.", "Wind over 20 breaks the frame.",
                                  "- Wind over 20 breaks the frame. → `wind.md`", "- id:wind"])
@pytest.mark.parametrize("name", ["flying", "buying"])
def test_a_note_found_wrong_goes_to_its_topics_history_as_it_was(ws, line, name):
    before = notes(ws, "flying")[0]
    done = do(ws, take_out(line, name))
    old, = topics.read_history(ws, "flying").notes
    assert old.id == "wind" and old.content_lines == before.content_lines
    assert old.fields["retired"] and "replaced_by" not in old.fields
    assert notes(ws, "flying") == [] and [b.id for b in notes(ws, "buying")] == ["shop"]
    assert topics.topic_names(ws) == ["buying"]                 # it was the topic's only note
    assert done.removed == 1 and done.notes == [] and done.files == ["orbital/topics/flying/_list.md"]
    held = files(ws)
    assert do(ws, take_out(line, name)).removed == 0 and files(ws) == held


def test_a_note_with_details_keeps_every_word_in_history(ws):
    note = ["Fly  **low** — 低飞.", "  Because of the wind:", "    - `gusts`  at noon"]
    topics.add_notes(ws, "flying", [topics.make_note(note[0], note[1:], id="low")])
    before = next(b for b in notes(ws, "flying") if b.id == "low").content_lines
    assert do(ws, take_out("- Fly **low** — 低飞.\n  Because of the wind:")).removed == 1
    assert "\n".join(topics.read_history(ws, "flying").notes[0].content_lines).encode() == "\n".join(before).encode()


@pytest.mark.parametrize("line", ["- Something never written.", "- Never tag it on…"])
def test_a_line_that_fits_no_note_or_two_takes_nothing_out(ws, line):
    topics.add_notes(ws, "flying", [topics.make_note("Never tag it on Friday."), topics.make_note("Never tag it on Sunday.")])
    before = files(ws)
    done = do(ws, take_out(line))
    assert files(ws) == before and (done.removed, done.files) == (0, [])
    assert any("nothing was taken out" in n for n in done.notes)


def test_a_rule_of_the_user_is_not_taken_out(ws):
    topics.add_notes(ws, "flying", [topics.make_note("Never fly on Sundays", id="sun", kind="rule")])
    before = files(ws)
    done = do(ws, take_out("- Never fly on Sundays"))
    assert files(ws) == before and done.removed == 0
    assert any("rule of the user" in n for n in done.notes)


def test_a_note_still_in_an_old_file_stays_there(ws):
    put(ws, "LESSONS.md", "# Lessons\n\n- Dry the kite first.\n  <!--mem id:dry created:2026-01-01-->\n")
    assert topic_record._find_replaced(ws, "- Dry the kite first.", set()) == ("LESSONS.md", "dry")
    assert topic_record.take_out(ws, "- Dry the kite first.") == ("", "id:dry is not in a topic yet; nothing was taken out")
    assert "Dry the kite first." in text(ws, "LESSONS.md")


def test_a_topic_whose_only_note_is_taken_out_stays_for_the_new_one_in_the_same_record(ws):
    done = do(ws, take_out("- Wind over 20 breaks the frame.") + add("flying", "- Pack the bag.\n  kind: fact"))
    assert (done.added, done.removed) == (1, 1)
    assert [b.text for b in notes(ws, "flying")] == ["Pack the bag."]
    assert topics.read_page(ws, "flying").when == "Before flying a kite"


def test_a_long_note_quoted_to_take_it_out_is_not_sent_back(ws):
    assert record_reply.ask_again(ws)("<orbit-record>" + take_out("- " + "word " * 500) + "</orbit-record>") is None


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


def test_the_delegate_only_line_is_not_the_users_words(ws):
    """Orbital adds it to the end of the user's own message (supervisor)."""
    rows = [{"role": "user", "source": "user", "content": "fix the kite" + on_block("codex")}]
    assert loop.user_texts(rows) == ["fix the kite"]
    done = do(ws, "<rule>do not edit files yourself</rule>", users=loop.user_texts(rows))
    assert any("not in the user's messages" in n for n in done.notes)


def test_a_long_note_is_sent_back_once_then_taken(ws):
    reply = "<orbit-record>" + add("flying", "- " + "word " * 500 + "\n  kind: fact") + "</orbit-record>"
    again = record_reply.ask_again(ws)(reply)
    assert "too long" in again
    assert do(ws, add("flying", "- " + "word " * 500 + "\n  kind: fact")).added == 1


def test_nothing_to_record_changes_nothing(ws):
    assert record_reply.parse(ws, "nothing to record").blocks == []


def test_agents_own_file_tools(ws):
    mine = "topics/flying/Launch limits (new).md"
    put(ws, mine, "- Wind over 25 is fine.\n  measured twice\n  kind: decision\n  before: launching\n"
                  "  also: buying\n  replaces: - Wind over 20 breaks the frame.\n")
    put(ws, "topics/_tray.md", "- A loose end\n  before: lunch\n")
    topic_record.absorb(ws)
    b, = notes(ws, "flying")
    assert b.text == "Wind over 25 is fine. measured twice"
    assert b.id and b.created and {k: b.fields.get(k) for k in ("kind", "before", "also", "replaces")} == {
        "kind": "decision", "before": "launching", "also": "buying", "replaces": "wind"}
    held = text(ws, mine)                                      # the file keeps the name the agent gave it
    assert "kind: decision" not in held and "replaces: -" not in held and "<!--mem" in held
    assert topics.read_history(ws, "flying").notes[0].id == "wind"
    for name, at in (("flying", ""), ("buying", "../flying/")):
        assert f"- Wind over 25 is fine. → `{at}Launch limits (new).md`" in text(ws, f"topics/{name}/_list.md")
    t, = notes(ws, topics.TRAY)
    assert t.text == "A loose end before: lunch"           # no kind: it is just text
    before = files(ws)
    topic_record.absorb(ws)
    assert files(ws) == before


@pytest.mark.parametrize("reply", ["nothing to record", "<orbit-record>" + add("flying", "- Kites need wind.\n  kind: fact")
                                   + "</orbit-record>"])
def test_notes_put_on_disk_are_labelled_by_a_record_in_the_reply(ws, reply):
    put(ws, "topics/flying/sundays.md", "- Never fly on Sundays.\n  kind: rule\n")
    put(ws, "topics/flying/limit.md", "- Wind over 25 is fine.\n  kind: fact\n  replaces: - Wind over 20 breaks the frame.\n")
    record_reply.apply(ws, record_reply.parse(ws, reply), session_id="s9", agent="codex")
    assert text(ws, "topics/flying/_list.md").startswith("- Never fly on Sundays. ")
    assert topics.read_history(ws, "flying").notes[0].id == "wind"
    assert "kind: rule" not in text(ws, "topics/flying/sundays.md")


@pytest.mark.parametrize("body", ["Never fly on Sundays.\nkind: rule\nIt is the law.\n",
                                  "# Never fly on Sundays.\n\nIt is the law.\n\n  kind: rule\n",
                                  "kind: rule\n\nNever fly on Sundays.\nIt is the law.\n"])
def test_a_file_without_a_bullet_but_with_a_kind_line_is_one_note(ws, body):
    put(ws, "topics/flying/sundays.md", body)
    topic_record.absorb(ws)
    b = notes(ws, "flying")[0]
    assert b.id and b.fields["kind"] == "rule" and b.text == "Never fly on Sundays. It is the law."
    before = files(ws)
    topic_record.absorb(ws)
    assert files(ws) == before


@pytest.mark.parametrize("body", ["Some thoughts of mine.\n\nMore.\n", "Lunch\nkind: vegetarian\n", "kind: rule\n"])
def test_a_persons_text_without_a_bullet_stays_as_it_is(ws, body):
    put(ws, "topics/flying/mine.md", body)
    topic_record.absorb(ws)
    assert text(ws, "topics/flying/mine.md") == body


def test_a_topic_an_agent_made_with_its_file_tools(ws):
    put(ws, "topics/repairs/_topic.md", "Before repairing a kite\n")
    put(ws, "topics/repairs/glue.md", "- Glue needs a day to dry.\n  kind: fact\n")
    topic_record.absorb(ws)
    page = topics.read_page(ws, "repairs")
    assert (page.title, page.when, page.fields["format"]) == ("repairs", "Before repairing a kite", "2")
    assert page.notes[0].fields["kind"] == "fact"
    assert "- Before repairing a kite. → `orbital/topics/repairs/_list.md`" in text(ws, "INDEX.md")


def test_an_agents_file_with_words_the_project_has_is_not_kept(ws):
    before = files(ws)
    put(ws, "topics/buying/wind.md", "- Wind over 20 breaks the frame.\n  kind: lesson\n")
    put(ws, "topics/flying/again.md", "- The shop closes at six.\n")
    put(ws, "topics/storms/_topic.md", "Before a storm\n")
    put(ws, "topics/storms/wind.md", "- Wind over 20 breaks the frame.\n")
    topic_record.absorb(ws)
    assert files(ws) == before
    put(ws, "topics/flying/a.md", "- New here.\n")
    put(ws, "topics/flying/b.md", "- New here.\n  kind: fact\n")
    topic_record.absorb(ws)
    assert [b.text for b in notes(ws, "flying")].count("New here.") == 1


def test_notes_that_were_there_are_never_taken_for_repeats(ws):
    topics.add_notes(ws, "buying", [topics.make_note("Wind over 20 breaks the frame.")])
    before = files(ws)
    topic_record.absorb(ws)
    assert files(ws) == before


def test_a_note_file_that_cannot_be_rewritten_stays_as_it_is(ws):
    p = os.path.join(ws, "orbital", "topics", "flying", "odd.md")
    raw = b"- The shop closes at six.\n  kind: fact\n  \xff\xfe\x81\n"
    with open(p, "wb") as f:
        f.write(raw)
    put(ws, "topics/flying/good.md", "- Good.\n  kind: fact\n")
    topic_record.absorb(ws)
    with open(p, "rb") as f:
        assert f.read() == raw
    assert next(b for b in notes(ws, "flying") if b.text == "Good.").fields["kind"] == "fact"


def test_what_a_forked_record_may_write_under_topics(ws):
    allow = memory_write_guard(ws, "codex")
    for rel in ("_tray.md", "flying/a-note.md", "flying/Any name.md", "flying/_topic.md",
                "new-topic/_topic.md", "new-topic/a-note.md"):
        assert allow(f"orbital/topics/{rel}") and allow(os.path.join(ws, "orbital", "topics", rel)), rel
    assert allow("orbital/instructions/user_directives.md")
    for rel in ("flying/_list.md", "new-topic/_list.md", "flying/_other.md", "flying/.md", "flying/a.txt", "new.md",
                "flying/deep/a.md", "history/flying.md", "_x/a.md", "../sub_agents/codex/MEMORY.md"):
        assert not allow(f"orbital/topics/{rel}"), rel


def test_orbitals_write_tool_keeps_ids_and_sends_dropped_notes_to_history(ws):
    out = EditTool(ws).execute(path="orbital/topics/flying/wind.md",
                               old_text="- Wind over 20 breaks the frame.\n",
                               new_text="- Wind over 20 breaks the frame.\n- Second\n")
    assert "success" in out.content
    ids = {b.text: b.id for b in notes(ws, "flying")}
    assert ids["Wind over 20 breaks the frame."] == "wind" and ids["Second"]
    WriteTool(ws).execute(path="orbital/topics/flying/wind.md", content="- Second\n")
    assert [b.id for b in notes(ws, "flying")] == [ids["Second"]]
    assert topics.read_history(ws, "flying").notes[0].text == "Wind over 20 breaks the frame."
    WriteTool(ws).execute(path="orbital/topics/flying/_topic.md", content="Flying at night\n")
    assert "Flying at night" in text(ws, "INDEX.md")


def test_a_note_orbitals_own_tool_writes_is_labelled_and_not_kept_twice(ws):
    WriteTool(ws).execute(path="orbital/topics/flying/string.md", content="- Use thick string.\n  kind: lesson\n")
    WriteTool(ws).execute(path="orbital/topics/buying/string.md", content="- Use thick string.\n  kind: lesson\n")
    b, = [b for n in ("flying", "buying") for b in notes(ws, n) if b.text == "Use thick string."]
    assert b.fields["kind"] == "lesson"


def test_orbitals_write_tools_say_when_a_note_was_not_kept_and_where_it_is(ws):
    copied = text(ws, "topics/flying/wind.md")
    out = WriteTool(ws).execute(path="orbital/topics/storms/wind.md", content=copied + "- A new one.\n").content
    assert '"Wind over 20 breaks the frame."' in out and "orbital/topics/flying/wind.md" in out and "A new one" not in out
    assert [b.text for b in notes(ws, "storms")] == ["A new one."]
    for body in ("- The shop closes at six.\n  kind: lesson\n", "The shop closes at six.\nkind: lesson\n"):
        out = WriteTool(ws).execute(path="orbital/topics/flying/shop.md", content=body).content
        assert "orbital/topics/buying/shop.md" in out
    out = EditTool(ws).execute(path="orbital/topics/flying/wind.md", old_text="- Wind over 20 breaks the frame.",
                               new_text="- Wind over 20 breaks the frame.\n- The shop closes at six.\n  kind: fact").content
    assert "orbital/topics/buying/shop.md" in out


def test_orbitals_write_tools_say_nothing_about_a_note_that_was_kept(ws):
    for path, body in (("flying/a.md", "- Use thick string.\n  kind: lesson\n  replaces: - Wind over 20 breaks the frame.\n"),
                       ("flying/_topic.md", "- The shop closes at six.\n"), ("_tray.md", "- Loose.\n")):
        out = WriteTool(ws).execute(path=f"orbital/topics/{path}", content=body).content
        assert "success" in out and "Note:" not in out, path
    # the copy that stays is the one just written
    out = WriteTool(ws).execute(path="orbital/topics/aaa/shop.md", content=text(ws, "topics/buying/shop.md")).content
    assert "Note:" not in out and [b.id for b in notes(ws, "aaa")] == ["shop"]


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
    agent_loop.history_session_id = "own-1"
    await agent_loop.run()
    assert llm.calls == 2
    row, = _memory_rows(session)
    assert row["content"].startswith("[MEMORY] This run is ending.") and len(row["content"]) < 1000
    entry = next(b for b in topics._notes_in(text(ws, "PROJECT_STATE.md"))[2] if b.text == "Kite built.")
    assert entry.fields["session"] == "own-1" and "id:" + entry.id in loop.build_topic_record_text(ws, [], [], session_id="own-1")
    assert "Kites need wind." in [b.text for b in notes(ws, "flying")]
    assert "- Kite built." in text(ws, "PROJECT_STATE.md") and "Building" not in text(ws, "PROJECT_STATE.md")
    assert "do the thing" in text(ws, "instructions/user_directives.md")
    assert "made up" not in text(ws, "instructions/user_directives.md")


@pytest.mark.asyncio
async def test_own_agent_tools_are_closed_and_it_is_asked_once_more(ws):
    llm, (session, tools, agent_loop) = _own(
        ws, _tool_calls(("c1", "edit", {"path": "orbital/topics/flying/wind.md", "old_text": "a", "new_text": "b"})),
        _reply("I noted it."), _reply("nothing to record"))
    before = files(ws)
    await agent_loop.run()
    assert llm.calls == 4
    assert tools.executed == [] and files(ws) == before


def test_code_in_a_recorded_note_is_kept_whole(ws):
    done = do(ws, add("flying", "- Rebuild like this:\n  ```sh\n  rm -rf x\n\n  # then install\n  npm ci\n  ```\n"
                                "  kind: lesson\n- Next note\n\n```\n# at the margin\n- run: x\n```"))
    assert done.added == 2
    said = [topics.words(b) for b in topics.read_page(ws, "flying").notes]
    assert "Rebuild like this: ```sh rm -rf x # then install npm ci ```" in said
    assert next(b for b in topics.read_page(ws, "flying").notes if "Rebuild" in b.text).fields["kind"] == "lesson"
    assert "# at the margin" in "".join(files(ws).values()) and "- run: x" in "".join(files(ws).values())


def test_an_empty_folder_is_no_topic(ws):
    os.makedirs(os.path.join(ws, "orbital", "topics", "releasing"))
    name, added, _said = topic_record.add_from_reply(
        ws, "releasing", ["- Tag first.", "- Then publish."], agent="claude-code", session_id="s", attrib=None)
    assert (name, added) == (topics.TRAY, 2)
    assert {topics.words(b) for b in notes(ws, topics.TRAY)} == {"Tag first.", "Then publish."}
    name, added, _said = topic_record.add_from_reply(
        ws, "releasing", ["- Tag it."], agent="claude-code", session_id="s", attrib=None, when="Before a release")
    assert (name, added) == ("releasing", 1) and topics.read_page(ws, "releasing").when == "Before a release"


def test_a_topic_of_a_newer_orbital_is_not_written(ws):
    put(ws, "topics/flying/_topic.md", "---\nformat: 9\nwhen: Before flying\n---\n")
    before = files(ws)
    done = do(ws, add("flying", "- Kites need wind.\n  kind: fact"))
    assert any("read-only" in n for n in done.notes) and notes(ws, topics.TRAY)[0].text == "Kites need wind."
    assert {k: v for k, v in files(ws).items() if k.startswith("flying/")} == \
        {k: v for k, v in before.items() if k.startswith("flying/")}


# --- notes an agent put in a place no agent is shown --------------------------

def everywhere(ws):
    """The words of every live note, each as often as it is there."""
    return [topics.words(b) for n in (*topics.topic_names(ws), topics.TRAY) for b in notes(ws, n)]


def append(ws, rel, more):
    put(ws, rel, text(ws, rel) + more)


NEAR = ["topics/loose.md", "topics/flying/sub/n.md", "topics/flying/sub/deeper/n.md", "topics/nothing-else/sub/n.md",
        "topics/flying/_other.md", "topics/flying/.hidden.md"]


@pytest.mark.parametrize("rel", NEAR)
def test_a_note_in_a_near_miss_place_comes_to_the_tray(ws, rel):
    before = files(ws)
    put(ws, rel, "- Kites need wind.\n  at least 8\n  kind: lesson\n  before: launching\n- String tears.\n")
    topic_record.absorb(ws)
    said = {topics.words(b): b for b in notes(ws, topics.TRAY)}
    assert set(said) == {"Kites need wind. at least 8", "String tears."}
    assert said["Kites need wind. at least 8"].fields["before"] == "launching" and all(b.id for b in said.values())
    assert not os.path.exists(os.path.join(ws, "orbital", rel))
    held = files(ws)
    assert set(held) - set(before) == {"_tray.md"}
    topic_record.absorb(ws)
    assert files(ws) == held


@pytest.mark.parametrize("rel", NEAR)
def test_the_other_text_of_such_a_file_stays(ws, rel):
    put(ws, rel, "# Thoughts\n\nSome prose.\n\n- Kites need wind.\n\n1. first step\n")
    topic_record.absorb(ws)
    assert [topics.words(b) for b in notes(ws, topics.TRAY)] == ["Kites need wind."]
    assert text(ws, rel) == "# Thoughts\n\nSome prose.\n\n1. first step\n"


@pytest.mark.parametrize("rel,body", [
    *((rel, "# Thoughts\n\nSome prose.\n") for rel in NEAR),
    ("topics/old-page.md", "---\nformat: 1\ntitle: Old\nwhen: Before old work\n---\n- A note of a page.\n"),
    ("topics/newer.md", "---\nformat: 9\n---\n- A note of a newer Orbital.\n"),
    ("topics/history/flying.md", "- An old note.\n"), ("topics/history/other.md", "- An old note.\n"),
    ("topics/flying/.trash/n.md", "- A note a sync program keeps.\n"),
])
def test_a_file_that_is_no_near_miss_is_not_touched(ws, rel, body):
    put(ws, rel, body)
    topic_record.absorb(ws)
    assert text(ws, rel) == body and notes(ws, topics.TRAY) == []


@pytest.mark.skipif(os.name == "nt", reason="symlinks need rights on Windows")
def test_a_link_in_a_near_miss_place_is_not_followed(ws):
    put(ws, "../README.md", "- A line of the project's own file.\n")
    os.symlink(os.path.join(ws, "README.md"), os.path.join(ws, "orbital", "topics", "readme.md"))
    topic_record.absorb(ws)
    assert text(ws, "../README.md") == "- A line of the project's own file.\n" and notes(ws, topics.TRAY) == []


@pytest.mark.parametrize("head", ["---\nformat: 2\ntitle: flying\nwhen: Before flying a kite\n---\n", "Before flying a kite\n"])
def test_a_note_under_a_topics_header_comes_to_the_tray_and_the_header_stays(ws, head):
    put(ws, "topics/flying/_topic.md", head + "\nA person's words.\n\n- Kites need wind.\n  kind: fact\n")
    topic_record.absorb(ws)
    assert [topics.words(b) for b in notes(ws, topics.TRAY)] == ["Kites need wind."]
    page = topics.read_page(ws, "flying")
    assert (page.title, page.when) == ("flying", "Before flying a kite") and page.body.strip() == "A person's words."


def test_a_when_line_written_as_a_bullet_is_no_note(ws):
    put(ws, "topics/repairs/_topic.md", "- Before repairing a kite\n")
    put(ws, "topics/repairs/glue.md", "- Glue dries slowly.\n")
    topic_record.absorb(ws)
    assert notes(ws, topics.TRAY) == [] and topics.read_page(ws, "repairs").when == "Before repairing a kite"


@pytest.mark.parametrize("record", [True, False])
def test_a_note_appended_to_a_list_comes_to_the_tray(ws, record):
    long = "Never fly " + "over the old town and " * 12 + "never at night"
    topics.add_notes(ws, "flying", [topics.make_note(long), topics.make_note("Ask first.", ["Always."], kind="rule")])
    topics.reconcile(ws)
    built = text(ws, "topics/flying/_list.md")
    append(ws, "topics/flying/_list.md", "\n- Kites need wind.\n  at least 8\n  kind: lesson\n- Wind over 20 breaks the frame.\n"
                                              "- The plan → `docs/plan.md`\n")
    if record:                                     # its notes rebuild the lists too
        do(ws, add("buying", "- Tape is sold out.\n  kind: fact"))
    else:
        topic_record.absorb(ws)
    b, plan = notes(ws, topics.TRAY)
    assert topics.words(b) == "Kites need wind. at least 8" and b.fields["kind"] == "lesson"
    assert topics.words(plan) == "The plan → `docs/plan.md`"
    assert text(ws, "topics/flying/_list.md") == built


def test_the_line_of_a_note_that_was_deleted_or_reworded_is_no_new_note(ws):
    topics.add_notes(ws, "flying", [topics.make_note("Kites need wind.", id="need"), topics.make_note("Stay.")])
    os.remove(os.path.join(ws, "orbital", "topics", "flying", "need.md"))
    put(ws, "topics/flying/wind.md", text(ws, "topics/flying/wind.md").replace("over 20", "over 30"))
    topic_record.absorb(ws)
    assert sorted(everywhere(ws)) == ["Stay.", "The shop closes at six.", "Wind over 30 breaks the frame."]


def test_the_line_of_an_empty_list_is_no_note(ws):
    put(ws, "topics/repairs/_topic.md", "Before repairing a kite\n")
    topic_record.absorb(ws)
    assert "No notes yet" in text(ws, "topics/repairs/_list.md")
    topic_record.absorb(ws)
    assert notes(ws, topics.TRAY) == []


def test_nothing_is_lost_or_doubled_by_many_near_misses(ws):
    copied = text(ws, "topics/flying/wind.md")
    for i, rel in enumerate(NEAR):
        put(ws, rel, f"- Fact {i}.\n  kind: fact\n- The same fact.\n- The shop closes at six.\n" + copied)
    append(ws, "topics/flying/_topic.md", "- Fact 10.\n- The same fact.\n")
    append(ws, "topics/buying/_list.md", "- Fact 11.\n- The same fact.\n- The shop closes at six.\n")
    put(ws, "topics/flying/good.md", "- The same fact.\n  kind: fact\n")
    topic_record.absorb(ws)
    assert sorted(everywhere(ws)) == sorted([*(f"Fact {i}." for i in range(len(NEAR))), "Fact 10.", "Fact 11.",
                                             "The same fact.", "The shop closes at six.", "Wind over 20 breaks the frame."])
    assert "The same fact." in {topics.words(b) for b in notes(ws, "flying")}
    held = files(ws)
    topic_record.absorb(ws)
    assert files(ws) == held


def test_the_notes_stay_where_they_are_when_the_tray_cannot_be_written(ws):
    put(ws, "topics/_tray.md", "---\nformat: 9\n---\n")
    put(ws, "topics/loose.md", "- Kites need wind.\n")
    put(ws, "topics/flying/good.md", "- Good.\n  kind: fact\n")
    topic_record.absorb(ws)
    assert text(ws, "topics/loose.md") == "- Kites need wind.\n"
    assert next(b for b in notes(ws, "flying") if b.text == "Good.").fields["kind"] == "fact"


# --- where Orbital's own tools write --------------------------------------------

NO_PLACE = ["flying/_list.md", "new-topic/_list.md", "flying/_other.md", "flying/.hidden.md", "flying/a.txt", "new.md",
            "flying/deep/a.md", "history/flying.md", "_x/a.md"]


@pytest.mark.parametrize("rel", NO_PLACE)
def test_orbitals_tools_refuse_a_place_no_agent_is_shown(ws, rel):
    from agent_os.agent.tools.read import ReadTool
    path = f"orbital/topics/{rel}"
    if not os.path.exists(os.path.join(ws, path)):
        put(ws, f"topics/{rel}", "- Old words.\n")
    before = files(ws)
    old = before[rel].split("\n")[0]
    for out in (WriteTool(ws).execute(path=path, content="- New.\n"),
                WriteTool(ws).execute(path=os.path.join(ws, path), content="- New.\n"),
                EditTool(ws).execute(path=path, old_text=old, new_text="- New.")):
        assert out.content.startswith("Error: ") and "\n" not in out.content
        assert "orbital/topics/<topic>/<name>.md" in out.content and "orbital/topics/_tray.md" in out.content
    assert files(ws) == before
    assert old in str(ReadTool(ws).execute(path=path).content)


def test_an_old_page_of_an_unconverted_project_can_still_be_edited(ws):
    put(ws, "topics/old-page.md", "---\nformat: 1\ntitle: Old\n---\n- A note.\n")
    assert "success" in EditTool(ws).execute(path="orbital/topics/old-page.md", old_text="A note.", new_text="Another.").content
    assert "success" in WriteTool(ws).execute(path="orbital/topics/old-page.md", content="---\nformat: 1\n---\n- Third.\n").content
    assert "- Third." in text(ws, "topics/old-page.md")


def test_a_project_without_topics_has_no_such_rule(tmp_path):
    assert "success" in WriteTool(str(tmp_path)).execute(path="orbital/topics/a/b/c.md", content="x\n").content


# --- labels without a kind ------------------------------------------------------

def test_before_and_also_count_without_a_kind_in_a_reply(ws):
    do(ws, add("flying", "- A power line kills.\n  before: flying outdoors\n  also: buying, nothing-like-it\n")
       + add("flying", "- Pack the bag.\n  also: bring string\n  replaces: nothing"))
    b = next(b for b in notes(ws, "flying") if "power" in b.text)
    assert b.text == "A power line kills." and (b.fields["before"], b.fields["also"]) == ("flying outdoors", "buying")
    assert text(ws, "topics/flying/_list.md").startswith("- A power line kills.")
    assert "A power line kills." in text(ws, "topics/buying/_list.md")
    assert "Pack the bag. also: bring string replaces: nothing" in everywhere(ws)      # names no topic: it is text


@pytest.mark.parametrize("own_tool", [True, False])
def test_before_counts_without_a_kind_in_a_new_file_of_a_topic(ws, own_tool):
    body = "- A power line kills.\n  before: flying outdoors\n"
    if own_tool:
        out = WriteTool(ws).execute(path="orbital/topics/flying/line.md", content=body).content
        assert "Note:" not in out
    else:
        put(ws, "topics/flying/line.md", body)
        topic_record.absorb(ws)
    b = next(b for b in notes(ws, "flying") if "power" in b.text)
    assert b.text == "A power line kills." and b.fields["before"] == "flying outdoors"


def test_before_in_a_persons_old_note_stays_text(ws):
    put(ws, "topics/flying/mine.md", "- Meet Ann\n  before: lunch\n")
    topics.reconcile(ws)                                       # as at the start of a run
    held = text(ws, "topics/flying/mine.md")
    topic_record.absorb(ws)
    EditTool(ws).execute(path="orbital/topics/flying/mine.md", old_text="- Meet Ann\n  before: lunch\n",
                         new_text="- Meet Ann\n  before: lunch\n- Kites need wind.\n  before: launching\n")
    assert text(ws, "topics/flying/mine.md").startswith(held)
    said = {topics.words(b): b for b in notes(ws, "flying")}
    assert "before" not in said["Meet Ann before: lunch"].fields
    assert said["Kites need wind."].fields["before"] == "launching"


# --- with the file history ------------------------------------------------------

from tests.unit.test_history_hooks import FakeProjects  # noqa: E402


@pytest.fixture
async def history(ws):
    from agent_os.history.service import FileHistory
    s = FileHistory(FakeProjects(ws), lambda pid: [], quiet=0.2, reconcile_every=0)
    await s.start()
    await s.wait_ready("p1")
    yield s.get_project("p1").store
    await s.stop()


def record(ws, store, rel, kind):
    with open(os.path.join(ws, "orbital", rel), "rb") as f:
        store.record(f"orbital/{rel}", f.read(), attrib={"kind": kind})


@pytest.mark.asyncio
@pytest.mark.parametrize("settled", [True, False])
async def test_a_note_an_agents_own_tool_overwrote_goes_to_history(ws, history, settled):
    rel = "topics/flying/wind.md"
    put(ws, rel, "- Something else.\n  kind: fact\n")
    if settled:
        record(ws, history, rel, "running")
        put(ws, rel, "- Something else again.\n  kind: fact\n")
    topic_record.absorb(ws)
    old, = topics.read_history(ws, "flying").notes
    assert old.id == "wind" and topics.words(old) == "Wind over 20 breaks the frame." and old.fields["retired"]
    assert "Wind over 20 breaks the frame." not in everywhere(ws)
    held = files(ws)
    topic_record.absorb(ws)
    assert files(ws) == held


@pytest.mark.asyncio
async def test_a_note_that_only_grew_or_moved_is_not_sent_to_history(ws, history):
    put(ws, "topics/flying/wind.md", "- Wind over 20 breaks the frame.\n  measured twice\n")
    put(ws, "topics/flying/shop.md", "- The shop closes at six.\n")
    put(ws, "topics/buying/shop.md", "- The shop sells string.\n")
    topic_record.absorb(ws)
    assert topics._history_names(ws) == []
    b, = [b for b in notes(ws, "flying") if "Wind" in b.text]
    assert b.id == "wind" and b.text.endswith("measured twice")
    assert sorted(everywhere(ws)) == ["The shop closes at six.", "The shop sells string.",
                                      "Wind over 20 breaks the frame. measured twice"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,label", [("user", None), ("outside", None), ("running", "lunch")])
async def test_before_in_a_new_note_of_a_person_stays_text(ws, history, kind, label):
    put(ws, "topics/flying/mine.md", "- Meet Ann\n  before: lunch\n")
    record(ws, history, "topics/flying/mine.md", kind)
    topic_record.absorb(ws)
    b = next(b for b in notes(ws, "flying") if "Ann" in b.text)
    assert b.fields.get("before") == label and ("before: lunch" in b.text) == (label is None)


@pytest.mark.asyncio
async def test_before_in_a_persons_old_note_stays_text_when_an_agent_drops_its_hidden_line(ws, history):
    put(ws, "topics/flying/mine.md", "- Meet Ann\n  before: lunch\n")
    topics.reconcile(ws)
    was = next(b for b in notes(ws, "flying") if "Ann" in b.text)
    put(ws, "topics/flying/mine.md", "- Meet Ann\n  before: lunch\n- Kites need wind.\n  before: launching\n")
    topic_record.absorb(ws)
    said = {topics.words(b): b for b in notes(ws, "flying")}
    assert said["Meet Ann before: lunch"].id == was.id
    assert said["Kites need wind."].fields["before"] == "launching"


def test_a_note_is_not_left_out_for_one_that_was_deleted_a_moment_ago(ws):
    """Also when nobody has looked at the files since."""
    from agent_os.agent import topic_move
    topic_move.first_use(ws)
    os.remove(os.path.join(ws, "orbital", "topics", "flying", "wind.md"))
    path = os.path.join(ws, "orbital", "topics", "buying", "wind.md")
    WriteTool(ws).execute(path=path, content="- Wind over 20 breaks the frame.\n")
    assert [b.text for b in notes(ws, "buying") if "Wind" in b.text] == ["Wind over 20 breaks the frame."]
    os.remove(path)
    do(ws, add("buying", "- Wind over 20 breaks the frame.\n  kind: fact"))
    assert [b.text for b in notes(ws, "buying") if "Wind" in b.text] == ["Wind over 20 breaks the frame."]
