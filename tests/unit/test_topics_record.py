"""The end-of-round record in a project with topics."""
import ntpath
import os

import pytest

from agent_os.agent import loop, record_reply, topic_record, topics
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
    topics.refresh_index(ws)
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


def test_the_request_says_what_a_note_is_and_where_it_goes(ws):
    forms = requests(ws)
    for form, t in forms.items():
        assert "Usually not; then write nothing." in t and "One fact per note, with its reason." in t, form
        assert "If no topic fits, make a new one" in t, form
        assert "DECISIONS" not in t and "LESSONS" not in t and "\x00" not in t and "{" not in t, form
    assert "- Building the kite." in forms["reply"] and "- Building the kite." in forms["own"]
    assert '<add path="orbital/topics/<a new topic>/" when="Before ' in forms["reply"]
    assert "_topic.md" in forms["tools"] and "Never edit a _list.md" in forms["tools"]
    assert "_list.md" not in forms["reply"]                      # its tools are closed
    for form, t in requests(ws, boundary="the last turn", memory_dir="/p/orbital").items():
        if form != "own":
            assert "the last turn\n" in t and "/p/orbital/topics/<" in t
            assert " orbital/" not in t.replace("\n", " ") and '"orbital/' not in t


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
    for path in ("orbital\\topics\\flying\\", "C:\\proj\\orbital\\topics\\flying\\_list.md", "/c/proj/orbital/topics/flying/"):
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
    await agent_loop.run()
    assert llm.calls == 2
    row, = _memory_rows(session)
    assert row["content"].startswith("[MEMORY] This run is ending.")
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
