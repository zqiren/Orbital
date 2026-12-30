"""Topics as folders of notes: format and store (agent_os/agent/topics.py)."""
import logging
import os
import random
import re
import shutil
import sys

import pytest

from agent_os.agent import record_reply, state_blocks, topic_move, topic_record, topic_tidy, topics
from tests.unit.topic_standin import restart

ORBITAL = "orbital"


@pytest.fixture
def ws(tmp_path):
    (tmp_path / ORBITAL / "topics").mkdir(parents=True)
    return str(tmp_path)


def put(ws, name, text, sub="topics"):
    p = os.path.join(ws, ORBITAL, sub, *name.split("/"))        # spelled as the product spells it
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(text if isinstance(text, bytes) else text.encode("utf-8"))
    return p


def get(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def index(ws):
    return get(topics.index_path(ws))


HEAD = "---\nformat: 2\ntitle: Releasing\nwhen: Releasing a version\n---\n"


def note(text, **labels):
    return topics.make_note(text, **labels)


def topic(ws, name, head=HEAD, **files):
    """A topic folder; ``files``: name -> text. Returns the folder."""
    if head is not None:
        put(ws, f"{name}/_topic.md", head)
    for n, text in files.items():
        put(ws, f"{name}/{n}.md", text)
    return topics.topic_dir(ws, name)


def listing(ws, name):
    return get(topics.page_path(ws, name)).splitlines()


def texts(ws, name):
    return [b.text for b in topics.read_page(ws, name).notes]


# --- hidden line ------------------------------------------------------------

def test_set_labels_keeps_unknown_labels_and_their_exact_text():
    lines = ["- A fact", '  <!--mem id:a  created:2026-01-01 mood-2:"x  y" shape:round-->', "  detail"]
    out = topics.set_labels(lines, {"before": "releasing a version", "id": "a"})
    assert out[1] == ('  <!--mem id:a  created:2026-01-01 mood-2:"x  y" shape:round '
                      'before:"releasing a version"-->')
    assert out[2] == "  detail"
    assert topics.set_labels(out, {"before": None}) == lines


def test_a_label_can_not_close_the_hidden_line():
    out = topics.make_note("A fact", id="a", before='run --> "it"\nnow')
    b = state_blocks.parse("\n".join(out))[1][0]
    assert len(out) == 2
    assert b.fields["before"] == 'run → "it" now'


def test_detail_that_looks_like_a_heading_or_a_note_stays_in_the_note():
    out = topics.make_note("Fact", ["# Title", "", "- item", "<!--mem id:x-->"], id="a")
    blocks = state_blocks.parse("\n".join(out))[1]
    assert len(blocks) == 1 and blocks[0].id == "a"
    assert blocks[0].end == len(out) - 1


# --- a topic is a folder ----------------------------------------------------

def test_each_note_is_a_file_named_after_its_id(ws):
    ids = topics.add_notes(ws, "releasing", [note("Never tag early", before="tagging"), note("The build takes an hour")],
                           title="Releasing", when="Before a release", today="2026-01-02")
    assert ids == ["never-tag-early", "the-build-takes-an-hour"]
    folder = topics.topic_dir(ws, "releasing")
    assert sorted(os.listdir(folder)) == ["_list.md", "_topic.md", "never-tag-early.md", "the-build-takes-an-hour.md"]
    assert get(os.path.join(folder, "_topic.md")) == "---\nformat: 2\ntitle: Releasing\nwhen: Before a release\n---\n"
    assert get(os.path.join(folder, "never-tag-early.md")) == (
        "- Never tag early\n  <!--mem before:tagging id:never-tag-early created:2026-01-02 touched:2026-01-02-->\n")
    assert topics.add_notes(ws, "releasing", [topics.read_page(ws, "releasing").notes[0].lines]) == ["never-tag-early"]
    assert len(os.listdir(folder)) == 4


def test_a_note_file_never_takes_the_place_of_another(ws):
    folder = topic(ws, "releasing", **{"mine": "- Something else\n  <!--mem id:other-->\n"})
    topics.add_notes(ws, "releasing", [note("Mine"), note("Odd id", id="A/b: c"), note("Device", id="con")])
    assert get(os.path.join(folder, "mine.md")).startswith("- Something else")
    assert {"mine-2.md", "a-b-c.md"} <= set(os.listdir(folder)) and "con.md" not in os.listdir(folder)
    assert len(texts(ws, "releasing")) == 4


def test_the_list_has_rules_then_warnings_then_the_newest(ws):
    long = "word " * 60
    topic(ws, "releasing",
          a="- Old note\n  <!--mem id:a created:2026-01-01-->\n",
          b="- New note\n  <!--mem id:b created:2026-03-01-->\n  its detail\n",
          c=f"- New warning {long}\n  <!--mem id:c created:2026-03-01 before:publishing-->\n",
          d="- Old warning\n  <!--mem id:d created:2026-01-01 before:tagging-->\n",
          e=f"- Rule {long}\n  <!--mem id:e created:2026-02-01 kind:rule-->\n")
    topics.reconcile(ws)
    rows = listing(ws, "releasing")
    assert rows[0] == f"- Rule {long.strip()} → `e.md`"
    assert rows[1] == "- Old warning → `d.md`"
    said = rows[2].removeprefix("- ").removesuffix(" → `c.md`")
    assert said.endswith("…") and 160 < len(said) <= 170
    assert rows[3:] == ["- New note → `b.md`", "- Old note → `a.md`"]
    assert [b.id for b in topics.read_page(ws, "releasing").notes] == list("edcba")


def test_a_rule_of_several_lines_stands_whole_in_the_list(ws):
    more = "word " * 60
    topic(ws, "a", r=f"- When you publish:\n  <!--mem id:r kind:rule also:b-->\n  - never on friday\n    {more}\n\n",
          n="- A note\n  <!--mem id:n-->\n  its detail\n")
    topic(ws, "b", y="- B\n  <!--mem id:y-->\n")
    topics.reconcile(ws)
    under = ["  - never on friday", f"    {more.rstrip()}"]
    assert listing(ws, "a") == ["- When you publish: → `r.md`", *under, "- A note → `n.md`"]
    assert listing(ws, "b") == ["- B → `y.md`", "- When you publish: → `../a/r.md`", *under]


@pytest.mark.parametrize("left", ["", "\n", "  <!--mem id:x created:2026-01-01 kind:rule-->\n"])
def test_a_note_file_that_was_emptied_is_not_listed(ws, left):
    topic(ws, "a", never_deploy=left, y="- Y\n")
    topics.reconcile(ws)
    assert listing(ws, "a") == ["- Y → `y.md`"]


def test_the_list_follows_every_change_of_a_note(ws):
    topic(ws, "releasing")
    topics.add_notes(ws, "releasing", [note("One"), note("Two")])
    assert listing(ws, "releasing") == ["- One → `one.md`", "- Two → `two.md`"]
    one = topics.read_page(ws, "releasing").notes[0]
    topics.change_note(ws, "releasing", one, ["- One, but better", *one.lines[1:]])
    assert listing(ws, "releasing")[0] == "- One, but better → `one.md`"
    with pytest.raises(topics.Changed):
        topics.change_note(ws, "releasing", one, ["- Late"])
    topics.retire(ws, "two")
    assert listing(ws, "releasing") == ["- One, but better → `one.md`",
                                        "- Replaced notes of this topic → `../history/releasing.md`"]


def test_a_list_that_is_current_is_not_written_again(ws):
    topic(ws, "releasing", a="- One\n")
    topics.reconcile(ws)
    path = topics.page_path(ws, "releasing")
    before = os.stat(path).st_mtime_ns
    topics.reconcile(ws)
    assert os.stat(path).st_mtime_ns == before
    put(ws, "releasing/_list.md", "- nonsense\n")
    topics.reconcile(ws)
    assert listing(ws, "releasing") == ["- One → `a.md`"]


def test_also_puts_a_line_in_the_list_of_the_other_topic(ws):
    topic(ws, "a", x="- A fact for both\n  <!--mem id:x also:b-->\n")
    topic(ws, "b", y="- B\n  <!--mem id:y-->\n")
    topics.add_notes(ws, topics.TRAY, [note("Loose", also="b")])
    assert listing(ws, "b") == ["- B → `y.md`", "- Loose → `../_tray.md`", "- A fact for both → `../a/x.md`"]      # the newest first
    assert texts(ws, "b") == ["B"]
    b = topics.read_page(ws, "a").notes[0]
    topics.change_note(ws, "a", b, topics.set_labels(b.lines, {"also": None}))
    assert "A fact for both" not in get(topics.page_path(ws, "b"))
    for row, name in ((r, "b") for r in listing(ws, "b")):
        target = re.search(r"`(.*)`", row).group(1)
        assert os.path.isfile(os.path.join(topics.topic_dir(ws, name), target))


# --- files an agent wrote ---------------------------------------------------

def test_a_file_an_agent_wrote_keeps_its_name_and_gets_an_id(ws):
    folder = topic(ws, "releasing", **{"My note 1": "- Never tag early\n  because it builds\n"})
    topics.reconcile(ws)
    assert "My note 1.md" in os.listdir(folder)
    b = topics.read_page(ws, "releasing").notes[0]
    assert b.id == "never-tag-early" and b.created and b.text == "Never tag early because it builds"
    assert listing(ws, "releasing") == ["- Never tag early → `My note 1.md`"]


def test_a_file_with_two_bullets_is_two_notes(ws):
    folder = topic(ws, "releasing", both="- One\n- Two\n")
    topics.reconcile(ws)
    assert listing(ws, "releasing") == ["- One → `both.md`", "- Two → `both.md`"]
    assert topics.retire(ws, "one")
    assert get(os.path.join(folder, "both.md")).startswith("- Two\n") and texts(ws, "releasing") == ["Two"]


def test_a_file_without_a_bullet_is_listed_and_left_as_it_is(ws):
    folder = topic(ws, "releasing", prose="# Tagging\n\nNever early.\n", blank="")
    topics.reconcile(ws)
    assert listing(ws, "releasing") == ["- Tagging → `prose.md`"]
    assert get(os.path.join(folder, "prose.md")) == "# Tagging\n\nNever early.\n"


@pytest.mark.parametrize("text", ["Before you tag a release\n", "- Before you tag a release", "when: Before you tag a release\n",
                                  "---\nwhen: Before you tag a release\n---\n"])
def test_a_topic_file_of_one_line_gets_its_header(ws, text):
    folder = topic(ws, "release-tags", head=text)
    assert topics.read_page(ws, "release-tags").when == "Before you tag a release"
    topics.reconcile(ws)
    lines = get(os.path.join(folder, "_topic.md")).split("\n")
    assert lines[0] == lines[4] == "---" and lines[5:] == [""]
    assert sorted(lines[1:4]) == ["format: 2", "title: release tags", "when: Before you tag a release"]
    assert "- Before you tag a release. → `orbital/topics/release-tags/_list.md`" in index(ws)
    assert listing(ws, "release-tags") == ["- No notes yet."]


def test_other_lines_of_a_topic_file_stay(ws):
    folder = topic(ws, "shipping", head="# Shipping it\n\nBefore shipping\nAsk Kim first.\n")
    topics.reconcile(ws)
    text = get(os.path.join(folder, "_topic.md"))
    assert text.startswith("---\nformat: 2\ntitle: Shipping it\nwhen: Before shipping\n---\n") and "Ask Kim first." in text
    topics.reconcile(ws)
    assert get(os.path.join(folder, "_topic.md")) == text


def test_a_folder_without_a_topic_file_gets_one(ws):
    folder = topic(ws, "how-to-ship", head=None, a="- One\n")
    assert topics.topic_names(ws) == ["how-to-ship"]
    topics.reconcile(ws)
    assert get(os.path.join(folder, "_topic.md")) == "---\nformat: 2\ntitle: how to ship\nwhen:\n---\n"
    assert "- how to ship. → `orbital/topics/how-to-ship/_list.md`" in index(ws)


def test_a_header_someone_added_to_is_left_alone(ws):
    head = HEAD.replace("---\n", "---\nowner: me\n", 1) + "\n\nMy own words.\n\n"
    folder = topic(ws, "releasing", head=head, a="# Mine\n\n- One\n\n  detail after a blank line\n\n| a | b |\n")
    topics.reconcile(ws)
    assert get(os.path.join(folder, "_topic.md")) == head
    assert re.sub(r"\n  <!--mem .*?-->", "", get(os.path.join(folder, "a.md"))) == \
        "# Mine\n\n- One\n\n  detail after a blank line\n\n| a | b |\n"


# --- what is a topic, what holds notes --------------------------------------

def test_only_folders_with_notes_or_a_topic_file_are_topics(ws):
    topic(ws, "a", x="- X\n")
    os.makedirs(topics.topic_dir(ws, "empty"))
    for rel in ("history/a.md", "_own/x.md", ".git/x.md", "loose.md"):
        put(ws, rel, "- Not a topic\n")
    assert topics.topic_names(ws) == ["a"]


def test_one_enumeration_of_note_files(ws):
    topic(ws, "a", x="- X\n  <!--mem id:x-->\n")
    topic(ws, "b", y="- Y\n  <!--mem id:y-->\n")
    topics.add_notes(ws, topics.TRAY, [note("T", id="t")])
    topics.add_history(ws, "a", [note("H", id="h")])
    topics.add_history(ws, "_unsorted", [note("U", id="u")])
    root = topics.topics_dir(ws)
    assert [os.path.relpath(p, root).replace(os.sep, "/") for p in topics.note_files(ws)] == [
        "a/x.md", "b/y.md", "_tray.md", "history/_unsorted.md", "history/a.md"]
    assert topics.project_ids(ws) == {"x", "y", "t", "h", "u"}


def test_find_topic_takes_a_name_a_folder_or_a_file_in_it(ws):
    topic(ws, "releasing", a="- A\n")
    for said in ("releasing", "Releasing", "`orbital/topics/releasing/`", "orbital/topics/releasing/_list.md",
                 "/p/orbital/topics/releasing/a.md", "..\\releasing\\a.md", "orbital/topics/releasing.md"):
        assert topics.find_topic(ws, said) == "releasing", said
    assert topics.find_topic(ws, "orbital/topics/_tray.md") == topics.find_topic(ws, "tray") == topics.TRAY
    assert topics.find_topic(ws, "nope") is topics.find_topic(ws, "") is None


def test_names_of_files_an_agent_may_write(ws):
    topic(ws, "releasing")

    def name(rel):
        return topics.page_name_for_path(os.path.join(topics.topics_dir(ws), *rel.split("/")), ws)
    assert name("_tray.md") == "_tray"
    assert name("releasing/x.md") == "releasing/x" and name("new/_topic.md") == "new/_topic"
    for rel in ("loose.md", "history/a.md", "releasing/x.txt", "a/b/c.md", "_x/a.md", "../INDEX.md"):
        assert name(rel) is None, rel


def test_new_topic_names():
    assert topics.new_topic_name("", "Releasing a version", ()) == "releasing-a-version"
    zh = topics.new_topic_name("发布", "发布新版本", ())
    assert re.fullmatch(r"topic-[0-9a-f]{6}", zh) and topics.valid_name(zh)
    assert topics.new_topic_name("", "发布 v2", ()).startswith("topic-")
    assert topics.new_topic_name("con", "发布", ()) != "con"
    assert topics.new_topic_name("releasing", "", ["Releasing"]) == "releasing-2"
    long = topics.new_topic_name("a" * 50, "", ())
    assert long == "a" * 36 and topics.new_topic_name("a" * 50, "", [long]) == long + "-2"


@pytest.mark.parametrize("wanted", ["history", "History", "_history", ".history", "tray", "_tray"])
def test_reserved_names_are_refused(wanted):
    assert topics.new_topic_name(wanted, "Old things", ()) == "old-things"
    assert topics.new_topic_name(wanted, wanted, ()).startswith("topic-")


def test_pages_of_the_old_form_are_left_alone_and_said_once(ws, caplog):
    page = "---\nformat: 1\ntitle: Releasing\nwhen: Releasing a version\n---\n\n- One\n"
    path = put(ws, "releasing.md", page)
    with caplog.at_level(logging.WARNING):
        topics.reconcile(ws)
        topics.reconcile(ws)
    assert get(path) == page and topics.topic_names(ws) == [] and topics.note_files(ws) == []
    assert len([r for r in caplog.records if "not converted" in r.getMessage()]) == 1


def test_a_loose_file_beside_topic_folders_is_said_once(ws, caplog):
    topic(ws, "a", x="- X\n")
    put(ws, "loose.md", "- Not seen\n")
    with caplog.at_level(logging.WARNING):
        topics.reconcile(ws)
        topics.reconcile(ws)
        put(ws, "later.md", "- Nor this\n")
        topics.reconcile(ws)
    said = [r.getMessage() for r in caplog.records if "not read" in r.getMessage()]
    assert len(said) == 2 and "loose.md" in said[0] and "later.md" in said[1]


# --- never lost, never overwritten ------------------------------------------

def test_a_higher_format_number_is_read_and_never_rewritten(ws):
    head = HEAD.replace("format: 2", "format: 3")
    folder = topic(ws, "releasing", head=head, a="- One\n", _list="- Built by a newer Orbital\n")
    topics.reconcile(ws)
    assert [get(os.path.join(folder, n)) for n in ("_topic.md", "a.md", "_list.md")] == [
        head, "- One\n", "- Built by a newer Orbital\n"]
    assert "Releasing a version" in index(ws) and texts(ws, "releasing") == ["One"]
    with pytest.raises(topics.ReadOnly):
        topics.add_notes(ws, "releasing", [note("Two")])


def test_a_file_that_is_not_text_is_listed_and_left_alone(ws):
    raw = b"- caf\xe9 \xff\n  <!--mem id:x-->\n"
    folder = topic(ws, "releasing", a=raw, b="- B\n")
    topics.reconcile(ws)
    with open(os.path.join(folder, "a.md"), "rb") as f:
        assert f.read() == raw
    assert any(ln.endswith("→ `a.md`") for ln in listing(ws, "releasing"))
    assert not topics.retire(ws, "x") and not os.path.exists(topics.history_path(ws, "releasing"))
    assert topics.add_notes(ws, "releasing", [note("Two")]) == ["two"]


def test_an_unreadable_file_keeps_its_lines(ws, monkeypatch):
    folder = topic(ws, "releasing", a="- One\n")
    topics.reconcile(ws)
    real = topics._read_bytes
    rows, line = listing(ws, "releasing"), next(ln for ln in index(ws).splitlines() if "releasing/" in ln)
    for name in ("a.md", "_topic.md"):
        path = os.path.join(folder, name)
        monkeypatch.setattr(topics, "_read_bytes", lambda p: None if p == path else real(p))
        topics.reconcile(ws)
        assert listing(ws, "releasing") == rows and line in index(ws)


def test_a_deleted_topic_leaves_the_index_and_is_not_restored(ws):
    folder = topic(ws, "releasing", a="- One\n")
    topics.reconcile(ws)
    shutil.rmtree(folder)
    topics.reconcile(ws)
    assert not os.path.exists(folder) and "releasing" not in index(ws)


def test_a_topic_leaves_with_its_last_note_unless_words_are_left(ws):
    a, b = topic(ws, "a", x="# About X\n\n- X\n"), topic(ws, "b", head=HEAD + "\nMy own words.\n", y="- Y\n")
    c = topic(ws, "c", z="Some prose\n\n- Z\n")
    topics.reconcile(ws)
    for n in "abc":
        topics.drop_notes(ws, n, topics.read_page(ws, n).notes)
    assert not os.path.exists(a)
    assert sorted(os.listdir(b)) == ["_list.md", "_topic.md"]
    assert get(os.path.join(c, "z.md")).strip() == "Some prose"


def test_the_tray_file_leaves_with_its_last_note(ws):
    topics.add_notes(ws, topics.TRAY, [note("One")])
    topics.drop_notes(ws, topics.TRAY, topics.read_page(ws, topics.TRAY).notes)
    assert not os.path.exists(topics.page_path(ws, topics.TRAY))


def test_ids_are_unique_in_the_whole_project(ws):
    put(ws, "DECISIONS_ARCHIVE.md", "# A\n\n- Same words\n  <!--mem id:same-words-->\n", sub="")
    topic(ws, "releasing", a="- Same words\n")
    topics.reconcile(ws)
    assert topics.read_page(ws, "releasing").notes[0].id == "same-words-2"


def test_two_notes_with_one_id_and_different_words_both_stay(ws):
    topic(ws, "a", one="- First\n  <!--mem id:x-->\n")
    topic(ws, "b", two="- Second\n  <!--mem id:x-->\n- Third\n  <!--mem id:y-->\n- Fourth\n  <!--mem id:y-->\n",
          three="- Fifth\n  <!--mem id:x-->\n")
    topics.reconcile(ws)
    notes = topics.read_page(ws, "a").notes + topics.read_page(ws, "b").notes
    assert {n.text for n in notes} == {"First", "Second", "Third", "Fourth", "Fifth"}
    assert len({n.id for n in notes}) == 5


def test_a_copy_left_by_a_stopped_move_is_removed(ws):
    topic(ws, "releasing", one="- One\n  <!--mem id:x kind:lesson-->\n", again="- One\n  <!--mem id:x-->\n")
    topic(ws, "shipping", only="- One\n  <!--mem id:x-->\n")
    put(ws, "_tray.md", "- One\n  <!--mem id:x-->\n- Two\n  <!--mem id:y-->\n")
    topics.reconcile(ws)
    assert [b.id for b in topics.read_page(ws, "releasing").notes] == ["x"]
    assert [b.id for b in topics.read_page(ws, "_tray").notes] == ["y"]
    assert topics.topic_names(ws) == ["releasing"]


@pytest.mark.parametrize("a,b,stay", [
    ("", " kind:rule", {"foo": "x"}), (" kind:rule", "", {"aaa": "x"}), ("", " before:tagging", {"foo": "x"}),
    (" kind:lesson", " kind:decision", {"foo": "x"}), (" kind:rule", " before:tagging", {"aaa": "x", "foo": "same"})])
def test_of_two_copies_the_protected_one_stays(ws, a, b, stay):
    topic(ws, "aaa", x=f"- Same\n  <!--mem id:x{a}-->\n")
    topic(ws, "foo", x=f"- Same\n  <!--mem id:x{b}-->\n")
    topics.reconcile(ws)
    assert {n: topics.read_page(ws, n).notes[0].id for n in topics.topic_names(ws)} == stay


def test_a_note_that_became_a_rule_is_another_note(ws):
    topic(ws, "a", x="- Same\n  <!--mem id:x-->\n")
    was = topics.read_page(ws, "a").notes[0]
    put(ws, "a/x.md", "- Same\n  <!--mem id:x kind:rule-->\n")
    topics.drop_notes(ws, "a", [was])
    with pytest.raises(topics.Changed):
        topics.change_note(ws, "a", was, ["- Other"])
    assert topics.read_page(ws, "a").notes[0].fields["kind"] == "rule"
    topic(ws, "b", x="- Same\n  <!--mem id:x-->\n")
    assert topics.add_notes(ws, "b", [topics.read_page(ws, "a").notes[0].lines]) != ["x"]      # not taken for the plain one


def test_a_stopped_retirement_is_finished_and_a_note_taken_back_stays(ws, monkeypatch):
    topic(ws, "a", x="- One\n  <!--mem id:x-->\n", y="- Two\n  <!--mem id:y-->\n")
    text = get(os.path.join(topics.topic_dir(ws, "a"), "x.md"))
    with monkeypatch.context() as m:
        m.setattr(topics, "drop_notes", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            topics.retire(ws, "x", replaced_by="y")
    assert set(texts(ws, "a")) == {"One", "Two"}
    topic_move.settle(ws)
    assert texts(ws, "a") == ["Two"] and [b.id for b in topics.read_history(ws, "a").notes] == ["x"]
    put(ws, "a/x.md", text)                                # the user restores the file
    topic_move.settle(ws)
    assert set(texts(ws, "a")) == {"One", "Two"}


def test_a_stopped_retirement_leaves_a_note_that_was_edited_since(ws, monkeypatch):
    topic(ws, "a", x="- One\n  <!--mem id:x-->\n")
    with monkeypatch.context() as m:
        m.setattr(topics, "drop_notes", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            topics.retire(ws, "x")
    put(ws, "a/x.md", "- One\n  <!--mem id:x kind:rule-->\n")
    topics.reconcile(ws)
    assert texts(ws, "a") == ["One"]


def test_an_edit_by_hand_counts_at_the_next_start_of_a_run(ws, monkeypatch):
    monkeypatch.setattr(topic_move, "_used", set())
    topic_move.first_use(ws)
    topics.add_notes(ws, "a", [note("Never on friday", kind="rule", id="r")], title="A", when="Before a")
    topic_move.first_use(ws)
    put(ws, "a/r.md", "- After 18:00 only\n  <!--mem id:r kind:rule-->\n")
    put(ws, "a/_topic.md", HEAD)
    topic_move.first_use(ws)
    assert listing(ws, "a") == ["- After 18:00 only → `r.md`"] and "Releasing a version" in index(ws)


def test_a_dropped_hidden_line_comes_back_with_the_note():
    prev = "- One\n  <!--mem id:x created:2026-01-01 touched:2026-01-01 before:tagging odd:1-->\n"
    out = topics.stamp_notes("- One\n  more\n", {"x"}, today="2026-02-02", prev=prev)
    b = state_blocks.parse(out)[1][0]
    assert b.id == "x" and b.fields["before"] == "tagging" and b.fields["odd"] == "1"
    assert b.fields["touched"] == "2026-02-02" and b.created == "2026-01-01"


def test_a_tool_that_overwrites_a_note_file_keeps_the_old_note_in_history(ws):
    folder = topic(ws, "releasing", a="- One\n  <!--mem id:x-->\n", b="- Two\n  <!--mem id:y-->\n")
    out = topics.on_write(ws, "releasing/a", "- Another fact\n")
    assert state_blocks.parse(out)[1][0].id == "another-fact"
    assert [b.id for b in topics.read_history(ws, "releasing").notes] == ["x"]
    assert "id:x" in topics.on_write(ws, "releasing/a", "- One\n")
    # the note stands in a second file too: not dropped, only moved
    put(ws, "releasing/c.md", get(os.path.join(folder, "b.md")))
    topics.on_write(ws, "releasing/b", "- Other\n")
    assert [b.id for b in topics.read_history(ws, "releasing").notes] == ["x"]
    assert topics.on_write(ws, "new/_topic", "Before new things\n") == "Before new things\n"


def test_retire_moves_the_note_word_for_word(ws):
    folder = topic(ws, "releasing", a="- One\n  <!--mem id:x-->\n  - detail\n", b="- Two\n  <!--mem id:y-->\n")
    assert topics.retire(ws, "x", replaced_by="y", today="2026-03-03")
    old = topics.read_history(ws, "releasing").notes[0]
    assert old.text == "One - detail" and old.fields["replaced_by"] == "y"
    assert [b.id for b in topics.read_page(ws, "releasing").notes] == ["y"]
    assert not os.path.exists(os.path.join(folder, "a.md"))
    topics.refresh(ws)
    assert "history" not in index(ws)


def test_a_write_by_someone_else_is_not_overwritten(ws, monkeypatch):
    folder = topic(ws, "releasing", a="- One\n  <!--mem id:x-->\n")
    real, once = topics.replace_note, []

    def slow(body, was, new):
        if not once:
            once.append(1)
            with open(os.path.join(folder, "a.md"), "a", encoding="utf-8") as f:
                f.write("- From another agent\n")
        return real(body, was, new)
    monkeypatch.setattr(topics, "replace_note", slow)
    b = topics.read_page(ws, "releasing").notes[0]
    topics.change_note(ws, "releasing", b, topics.set_labels(b.lines, {"before": "tagging"}))
    assert texts(ws, "releasing") == ["One", "From another agent"]
    assert topics.read_page(ws, "releasing").notes[0].fields["before"] == "tagging"


def test_a_file_that_appears_under_the_same_name_is_not_overwritten(ws, monkeypatch):
    folder = topic(ws, "releasing")
    real, once = topics._replace, []

    def slow(path, *a, **k):
        if path.endswith("mine.md") and not once:
            once.append(1)
            put(ws, "releasing/mine.md", "- Theirs\n")
        return real(path, *a, **k)
    monkeypatch.setattr(topics, "_replace", slow)
    topics.add_notes(ws, "releasing", [note("Mine")])
    assert get(os.path.join(folder, "mine.md")) == "- Theirs\n" and set(texts(ws, "releasing")) == {"Mine", "Theirs"}


def test_a_topic_is_made_only_with_a_title_or_a_when_line(ws):
    with pytest.raises(FileNotFoundError):
        topics.add_notes(ws, "releasing", [note("One")])
    assert topics.topic_names(ws) == []
    topics.add_notes(ws, "release-tags", [note("One")], when="Before tagging")
    page = topics.read_page(ws, "release-tags")
    assert (page.title, page.when) == ("release tags", "Before tagging")


def test_new_notes_go_first_in_the_tray_and_warnings_before_the_rest(ws):
    put(ws, "_tray.md", "- Old warning\n  <!--mem id:w1 before:tagging-->\n- Old note\n  <!--mem id:n1-->\n")
    topics.add_notes(ws, topics.TRAY, [note("New note"), note("New warning", before="publishing")])
    assert texts(ws, topics.TRAY) == ["Old warning", "New warning", "New note", "Old note"]


# --- the index --------------------------------------------------------------

def test_index_lines_tray_and_key_part(ws):
    put(ws, "INDEX.md", "# INDEX\n\n## Key files\n- `CLAUDE.md` — how to build\n", sub="")
    topic(ws, "releasing", a="- A\n  <!--mem id:a before:\"tagging a release\"-->\n")
    topics.add_notes(ws, topics.TRAY, [note("Loose end", before="rebooting")])
    topics.refresh(ws)
    text = index(ws)
    assert text.startswith("# INDEX\n\n## Key files\n- `CLAUDE.md` — how to build\n\n<!--topics:start")
    assert "- Releasing a version. → `orbital/topics/releasing/_list.md`" in text
    assert "- Loose end\n" in text
    assert "tagging a release" not in text.lower() and "rebooting" not in text   # warnings stay in the topic
    assert text.rstrip().endswith("<!--topics:end-->")
    before = os.stat(topics.index_path(ws)).st_mtime_ns
    assert topics.refresh(ws) is False
    assert os.stat(topics.index_path(ws)).st_mtime_ns == before


def test_a_line_a_person_put_between_the_markers_is_kept(ws):
    topic(ws, "releasing", a="- A\n")
    topics.reconcile(ws)
    path = topics.index_path(ws)
    text = get(path).replace("<!--topics:end-->", "- `docs/map.md` — my own map\n<!--topics:end-->")
    put(ws, "INDEX.md", text, sub="")
    topics.reconcile(ws)
    key, region = topics.split_index(index(ws))
    assert "- `docs/map.md` — my own map" in key and "docs/map.md" not in "\n".join(region)
    topics.reconcile(ws)
    assert index(ws).count("docs/map.md") == 1


def test_an_index_cut_from_the_end_is_rebuilt(ws):
    for n in "abc":
        topic(ws, n, HEAD.replace("Releasing a version", f"When {n}"), x=f"- {n}\n")
    put(ws, "INDEX.md", "# INDEX\n- `x/` — X\n", sub="")
    topics.reconcile(ws)
    full = index(ws)
    put(ws, "INDEX.md", full[:full.index("topics/b/")], sub="")
    topics.reconcile(ws)
    assert index(ws) == full


def test_history_that_no_topic_links_to_is_in_the_index(ws):
    topic(ws, "a", x="- A\n  <!--mem id:x-->\n", y="- A2\n  <!--mem id:y-->\n")
    topic(ws, "b", z="- B\n  <!--mem id:z-->\n")
    topics.add_notes(ws, topics.TRAY, [note("T")])
    topics.add_history(ws, "_unsorted", [note("Old")], title="not known")
    for i in ("x", "z", topics.read_page(ws, topics.TRAY).notes[0].id):
        assert topics.retire(ws, i)                         # b and the tray are gone, their history stays
    topics.reconcile(ws)
    line = [ln for ln in index(ws).splitlines() if "history/" in ln]
    assert line == [f"{topics.HISTORY_LINE} `orbital/topics/history/_tray.md`, "
                    "`orbital/topics/history/_unsorted.md`, `orbital/topics/history/b.md`"]
    assert "`../history/a.md`" in get(topics.page_path(ws, "a"))
    # both marks deleted by hand: the line is built again, not kept twice
    put(ws, "INDEX.md", "\n".join(ln for ln in index(ws).split("\n") if "topics:" not in ln), sub="")
    topics.reconcile(ws)
    assert index(ws).count(topics.HISTORY_LINE) == 1


@pytest.mark.parametrize("marks", [True, False])
@pytest.mark.parametrize("known", [True, False])               # is the old region in the state file
def test_an_index_in_an_earlier_builds_words_is_rebuilt(ws, marks, known):
    topic(ws, "releasing", a="- A\n")
    topics.add_history(ws, "gone", [note("Old")], title="Gone")
    put(ws, "INDEX.md", "# INDEX\n- `x/` — X\n", sub="")
    topics.reconcile(ws)
    new = index(ws)
    old = new.replace("open the list before", "open the file before").replace("no topic links", "no topic page links")
    assert old.count("open the file before") == old.count("no topic page links") == 1
    put(ws, "INDEX.md", old if marks else "\n".join(ln for ln in old.split("\n") if "topics:" not in ln), sub="")
    if known:
        topics.update_state(ws, region=topics.split_index(old)[1])
    topics.reconcile(ws)
    text = index(ws)
    assert "open the file" not in text and "no topic page" not in text
    assert [ln for ln in text.split("\n") if ln] == [ln for ln in new.split("\n") if ln]


def test_off_by_default_and_per_project(ws, monkeypatch):
    topics.update_state(ws, adopted="2026-12-26")
    monkeypatch.setattr(topics, "ENABLED", False)
    assert not topics.active(ws)
    monkeypatch.setattr(topics, "ENABLED", True)
    assert topics.active(ws)
    put(ws, topics.STATE_FILENAME, "{broken", sub="")
    assert not topics.active(ws)


def test_losing_the_bookkeeping_loses_no_note(ws):
    topic(ws, "releasing", a="- One\n")
    topics.reconcile(ws)
    os.remove(os.path.join(ws, ORBITAL, topics.STATE_FILENAME))
    topics.reconcile(ws)
    assert texts(ws, "releasing") == ["One"] and "releasing/_list.md" in index(ws)


def test_file_history_tracks_the_tray_and_replaced_notes_but_not_the_rest_of_orbital(ws):
    from agent_os.history import rules
    put(ws, "_tray.md", "- One\n")
    put(ws, "history/releasing.md", HEAD)
    assert rules.list_topic_pages(ws) == ["orbital/topics/_tray.md", "orbital/topics/history/releasing.md"]
    for rel in rules.list_topic_pages(ws):
        assert not rules.is_denied(rel) and not rules.is_layer1(rel)
    for rel in ("orbital/sessions/a.md", "orbital/backups/topics/a.md", "orbital/.topics.json"):
        assert rules.is_denied(rel)


def test_a_long_old_file_is_read_once_not_once_per_note(ws, monkeypatch):
    os.makedirs(os.path.join(ws, "orbital"), exist_ok=True)
    with open(os.path.join(ws, "orbital", "DECISIONS.md"), "w", encoding="utf-8") as f:
        f.write("# Decisions\n" + "".join(f"- Hull {i} is blue.\n" for i in range(60)))
    read = []
    real = topic_move.old_notes
    monkeypatch.setattr(topic_move, "old_notes", lambda *a: read.append(a) or real(*a))
    topic_move.first_use(ws)
    assert len(topic_move.pending(ws)["DECISIONS.md"]) == 60 and len(read) < 10


# --- a write touches only the topic that changed ----------------------------

_seen = {"on": None}


def _watch(event, args):
    log = _seen["on"]
    if log is not None and args and isinstance(args[0], str):
        if event == "open":
            log["opened"].append(args[0])
        elif event in ("os.scandir", "os.listdir"):
            log["listed"].append(args[0])


sys.addaudithook(_watch)


class Watched:
    """Every file opened and folder listed under orbital/topics meanwhile, by topic."""
    def __init__(self, ws):
        self.root = os.path.join(topics.topics_dir(ws), "")

    def __enter__(self):
        self.log = _seen["on"] = {"opened": [], "listed": []}
        return self

    def __exit__(self, *_a):
        _seen["on"] = None

    def topics(self, what):
        return {p[len(self.root):].split(os.sep)[0] for p in self.log[what] if p.startswith(self.root)
                and p != self.root} - {"_tray.md", "history", ""}

    def notes_of(self):
        return {p[len(self.root):].split(os.sep)[0] for p in self.log["opened"] if p.startswith(self.root)
                and p.endswith(".md") and os.path.basename(p)[0] != "_"} - {"history"}


@pytest.fixture
def many(ws, monkeypatch):
    """Thirty topics in use, some of whose notes name the next topic too."""
    monkeypatch.setattr(topics, "ENABLED", True)
    for i in range(30):
        topic(ws, f"t{i:02}", HEAD.replace("Releasing a version", f"Before thing {i}"), **{
            f"n{i}-{k}": f"- Fact {i}.{k}\n  <!--mem id:n{i}-{k} created:2026-01-0{k + 1}"
                         + (f" also:t{(i + 1) % 30:02}" if k == 0 else "") + "-->\n" for k in range(4)})
    topics.update_state(ws, format=2, adopted="x")
    topic_move.first_use(ws)
    return ws


def recorded(ws, name, body):
    done = record_reply.apply(ws, record_reply.parse(
        ws, f'<orbit-record>\n<add path="orbital/topics/{name}/">\n{body}\n</add>\n</orbit-record>'),
        session_id="s", agent="codex")
    return done.added


def test_a_record_opens_no_note_of_another_topic(many):
    with Watched(many) as w:
        assert recorded(many, "t05", "- A new fact\n  kind: fact") == 1
    assert w.notes_of() == {"t05"}
    with Watched(many) as w:
        topics.add_notes(many, "t05", [note("Another one", also="t09")])
    assert w.topics("listed") == {"t05"}, "the write itself looks at no other folder"
    assert w.topics("opened") == {"t05", "t06", "t09"} and w.notes_of() == {"t05"}      # of the two it names the list alone
    assert "Another one" in get(topics.page_path(many, "t09")) and "Fact 9.1" in get(topics.page_path(many, "t09"))


def test_a_message_in_a_quiet_project_opens_no_note(many):
    with Watched(many) as w:
        topic_move.first_use(many)
    assert w.topics("opened") == set() and len(w.topics("listed")) == 30


def test_a_tidy_job_opens_only_the_topics_it_is_about(many):
    ids = topics.add_notes(many, topics.TRAY, [note(f"Loose {i}") for i in range(10)])
    with Watched(many) as w:
        job = topic_tidy.next_job(many)
        assert job.key == "tray"
        job.apply({"notes": {ids[0]: {"topic": "t03"}, ids[1]: {"topic": "t04"}}})
    assert w.notes_of() == {"t03", "t04"}
    put(many, "LESSONS.md", "- Old one\n  <!--mem id:o1 created:2026-01-01-->\n- Old two\n  <!--mem id:o2 created:2026-01-01-->\n", sub="")
    topics.update_state(many, pending={"LESSONS.md": ["o1", "o2"]}, planned=["o1", "o2"])
    topic_move.first_use(many)
    with Watched(many) as w:
        job = topic_tidy.next_job(many)
        assert job.key == "old:LESSONS.md"
        job.apply({"notes": {"o1": {"topic": "t07"}, "o2": {"topic": "t08"}}})
    assert w.notes_of() == {"t07", "t08"} and "Old one" in get(topics.page_path(many, "t07"))


def test_what_others_do_shows_in_the_lists_with_the_next_message(many):
    folder = topics.topic_dir(many, "t01")
    put(many, "t01/n1-1.md", "- Said better\n  <!--mem id:n1-1-->\n")
    os.remove(os.path.join(folder, "n1-2.md"))
    os.rename(os.path.join(folder, "n1-3.md"), os.path.join(topics.topic_dir(many, "t02"), "n1-3.md"))
    put(many, "made-by-hand/_topic.md", "Before something new\n")
    put(many, "made-by-hand/a.md", "- By hand\n")
    shutil.rmtree(topics.topic_dir(many, "t20"))
    topic_move.first_use(many)
    assert {ln.split(" → ")[0] for ln in listing(many, "t01")} == {"- Fact 1.0", "- Said better", "- Fact 0.0"}
    assert "- Fact 1.3 → `n1-3.md`" in listing(many, "t02")
    assert listing(many, "made-by-hand") == ["- By hand → `a.md`"] and topics.read_page(many, "made-by-hand").notes[0].id
    assert "- Before something new. → `orbital/topics/made-by-hand/_list.md`" in index(many) and "t20/" not in index(many)
    assert not any("Fact 20.0" in ln for ln in listing(many, "t21"))
    with Watched(many) as w:
        topic_move.first_use(many)
    assert w.topics("opened") == set()


def test_the_other_list_follows_also_in_an_edit_by_hand(many):
    def write(also):
        put(many, "t01/n1-1.md", f"- Fact 1.1\n  <!--mem id:n1-1{also}-->\n")
        topic_move.first_use(many)
        return [n for n in topics.topic_names(many) if n != "t01" and "Fact 1.1" in get(topics.page_path(many, n))]
    assert write(" also:t10") == ["t10"]
    assert write(" also:t11,t12") == ["t11", "t12"]
    assert write("") == []
    assert "- Fact 10.1 → `n10-1.md`" in listing(many, "t10")


def test_a_note_file_copied_by_hand(many):
    text = get(os.path.join(topics.topic_dir(many, "t01"), "n1-1.md"))
    put(many, "t05/copy.md", text)
    put(many, "t06/other.md", text.replace("Fact 1.1", "Other words"))
    topic_move.first_use(many)
    held = [(n, b.text) for n in topics.topic_names(many) for b in topics.read_page(many, n).notes
            if b.text in ("Fact 1.1", "Other words")]
    assert held == [("t01", "Fact 1.1"), ("t06", "Other words")]
    assert topics.read_page(many, "t06").notes[0].id != "n1-1" and len(topics.project_ids(many)) == 121


@pytest.mark.parametrize("a,b", [("发布前检查", "发布前检查"), ("Same start of a rather long first line, one", "Same start of a rather long first line, two")])
def test_notes_whose_ids_would_be_the_same_get_two(many, a, b):
    one, = topics.add_notes(many, "t01", [topics.make_note(a, ["x"])])
    two, = topics.add_notes(many, "t02", [topics.make_note(b, ["y"])])
    assert one != two and two == one + "-2"


def test_the_same_words_for_another_topic_and_an_unclear_replaces(many):
    assert recorded(many, "t09", "- Fact 1.1\n  kind: fact") == 0
    topics.add_notes(many, "t03", [topics.make_note("Twice", ["a"])])
    topics.add_notes(many, "t04", [topics.make_note("Twice", ["b"])])
    recorded(many, "t09", "- Newer\n  kind: fact\n  replaces: Twice")
    assert "Twice" in texts(many, "t03")[0] + texts(many, "t04")[0] and not topics._history_names(many)
    recorded(many, "t09", "- Newest\n  kind: fact\n  replaces: Fact 2.2")
    assert "Fact 2.2" not in texts(many, "t02") and [b.id for b in topics.read_history(many, "t02").notes] == ["n2-2"]


def test_an_open_chat_that_writes_an_old_file_is_heard_with_the_next_message(many):
    put(many, "DECISIONS.md", "# DECISIONS\n\n- Chosen in an open chat\n", sub="")
    topic_move.first_use(many)
    assert texts(many, topics.TRAY) == ["Chosen in an open chat"]
    assert topic_move.old_notes(many, "DECISIONS.md") == []
    with Watched(many) as w:
        topic_move.first_use(many)               # what Orbital wrote there itself is no news
    assert w.topics("opened") == set()


def test_a_note_an_agent_wrote_is_still_news_after_orbital_wrote_beside_it(many):
    """Another chat's record lands in the topic before this one's is taken in."""
    put(many, "t01/mine.md", "- By an agent's shell\n  kind: lesson\n  before: tagging\n")
    topics.add_notes(many, "t01", [note("From another chat")])
    topic_record.absorb(many)
    b = next(b for b in topics.read_page(many, "t01").notes if b.text.startswith("By an agent"))
    assert (b.fields["kind"], b.fields["before"], b.text) == ("lesson", "tagging", "By an agent's shell")


def test_only_notes_still_to_be_compared_are_kept_in_the_bookkeeping(many):
    assert not {"fresh", "compared"} & set(topics.read_state(many))
    ids = topics.add_notes(many, "t01", [note("One"), note("Two")])
    topics.add_notes(many, "t02", [note("Sorted old one")], fresh=False)
    topics.add_notes(many, topics.TRAY, [note("Loose")])
    put(many, "t03/x.md", "- By hand\n")
    topic_move.first_use(many)
    assert topics.read_state(many)["fresh"] == {"t01": ids, "t03": ["by-hand"]}
    topics.retire(many, ids[0])
    topics.add_notes(many, "t04", [b.lines for b in topics.read_page(many, "t01").notes if b.id in (ids[1], "n1-1")])
    topics.drop_notes(many, "t01", [b for b in topics.read_page(many, "t01").notes if b.id in (ids[1], "n1-1")])
    assert topics.read_state(many)["fresh"] == {"t03": ["by-hand"], "t04": [ids[1]]}      # one that moved stays as it was


@pytest.mark.parametrize("seed", range(6))
def test_what_is_remembered_is_what_the_files_say(many, seed):
    """After any mix of writes by Orbital and by others: the table is the one a
    new start builds, and a start finds nothing to change in lists and index."""
    r = random.Random(seed)
    root = topics.topics_dir(many)
    for n in ("t01", "t02", "t03"):                                  # three with a divided list
        put(many, f"{n}/_topic.md", HEAD.replace("title:", "list-one: Before one\nlist-two: Before two\ntitle:"))

    def files():
        return {p: get(p) for d, _s, names in os.walk(root) for n in names for p in [os.path.join(d, n)]} | {"": index(many)}
    for step in range(40):
        name = r.choice([*topics.topic_names(many), "t01", "t02", "t03"])
        held = topics.read_page(many, name).notes
        b = r.choice(held) if held else None
        also = r.choice(topics.topic_names(many))
        do = r.randrange(9)
        if do == 0 or b is None:
            topics.add_notes(many, r.choice([name, topics.TRAY]) if b else topics.TRAY, [note(f"New {seed}.{step}", also=r.choice(["", also]))])
        elif do == 1:
            topics.retire(many, b.id)
        elif do == 2:
            topics.change_note(many, name, b, topics.set_labels(b.lines, {
                "also": r.choice([None, also]), "part": r.choice([None, "one", "two", "three"]), "before": r.choice([None, None, "it"])}))
        elif do == 3 and b.id:
            topics.add_notes(many, also, [b.lines])
            topics.drop_notes(many, name, [b] if also != name else [])
            topics.refresh(many, [name, also])               # as every job ends
        elif do == 4:
            put(many, f"{name}/by-hand-{step}.md", f"- By hand {step}\n" + r.choice(["", "  kind: fact\n", f"  also: {also}\n  kind: lesson\n"]))
        elif do == 5:
            put(many, f"{also}/copy-{step}.md", "\n".join(b.lines))
        elif do == 6:
            os.remove(topics.read_page(many, name).file_of(b).path)
        elif do == 7:
            recorded(many, name, f"- Recorded {step}\n  kind: fact\n  replaces: {topics._first_line(b)}")
        elif do == 8:
            put(many, f"{name}/_list.md", f"- Put in the list {step}\n")
        if r.random() < 0.5:
            topic_move.first_use(many)
    topic_move.first_use(many)
    now, was = topics.table(many), files()
    new = topics.Table(many)
    for p in new.places():
        new.read(p)
    assert (new.marks, new.shelves.keys(), now.by_others) == (now.marks, now.shelves.keys(), set())
    for n, s in new.shelves.items():
        assert {**vars(s), "size": 0} == {**vars(now.shelves[n]), "size": 0}
    assert {i: sorted(k.path for k in v) for i, v in new.ids.items()} == {i: sorted(k.path for k in v) for i, v in now.ids.items()}
    assert max(map(len, (new_live for i in new.ids if (new_live := new.live(i))))) == 1
    restart(many)
    topic_move.first_use(many)
    assert files() == was


def test_a_file_that_could_not_be_opened_for_a_moment_is_read_the_next_time(many, monkeypatch):
    path = put(many, "t01/x.md", "- Held open elsewhere\n  <!--mem id:held-->\n")

    def held(p, *a, **k):
        if p == path:
            raise PermissionError(13, "Permission denied", p)       # as Windows answers
        return open(p, *a, **k)
    with monkeypatch.context() as m:
        m.setattr(topics, "open", held, raising=False)
        topic_move.first_use(many)
        assert "held" not in topics.project_ids(many)
    topic_move.first_use(many)
    assert "held" in topics.project_ids(many) and "- Held open elsewhere → `x.md`" in listing(many, "t01")
    with Watched(many) as w:
        topic_move.first_use(many)
    assert w.topics("opened") == set()


def test_notes_that_get_their_id_at_the_same_time_get_different_ones(many):
    for n in "abc":
        put(many, f"t01/{n}.md", f"- Same first line\n  other detail {n}\n")
        put(many, f"t0{'234'['abc'.index(n)]}/copy.md", f"- Fact 1.1\n  <!--mem id:n1-1-->\n  other detail {n}\n")
    topic_move.first_use(many)
    ids = [b.id for n in topics.topic_names(many) for b in topics.read_page(many, n).notes]
    assert len(ids) == len(set(ids)) == 126 and None not in ids


# --- more topics than the index holds ----------------------------------------

def topic_rows(ws):
    return [ln for ln in topics.split_index(index(ws))[1] if ln.startswith("- ")]


def test_the_index_holds_the_topics_changed_last_and_one_line_for_the_rest(ws, monkeypatch):
    head = topics.index_tokens(ws, [])                                        # its path is not as long on every Mac
    long = "Before starting, changing or shipping anything in the area of number"
    for i in range(70):
        topic(ws, f"t{i:03}", HEAD.replace("Releasing a version", f"{long} {i}"), a=f"- Fact {i}\n  <!--mem id:a{i} created:2026-01-01 "
              f"touched:2026-{1 + i // 28:02}-{1 + i % 28:02}-->\n")
    topics.reconcile(ws)
    full = [f"- {long} {i}. → `orbital/topics/t{i:03}/_list.md`" for i in range(70)]
    assert topic_rows(ws) == full and not os.path.exists(topics.all_path(ws))
    monkeypatch.setattr(topics, "INDEX_TOKENS", head + 1050)                       # over the tokens: the oldest keep a title
    topics.refresh(ws)
    got = topic_rows(ws)
    n = sum(ln.startswith("- Releasing. →") for ln in got)
    assert 0 < n < 70 and got[n:] == full[n:] and not os.path.exists(topics.all_path(ws))
    assert got[0] == "- Releasing. → `orbital/topics/t000/_list.md`"
    size = topics.index_tokens(ws, got)
    assert size <= head + 1050 < size + topics.index_tokens(ws, [full[0]]) - head     # no more than needed
    b = topics.read_page(ws, "t000").notes[0]                                  # a note: its full line, another gives way
    topics.change_note(ws, "t000", b, topics.set_labels(b.lines, {"touched": "2026-12-01"}))
    topics.refresh(ws)
    now = topic_rows(ws)
    assert now[0] == full[0] and sum(x != y for x, y in zip(got, now)) == 2
    monkeypatch.setattr(topics, "INDEX_LINES", 40)                             # over the lines: the oldest leave
    topics.refresh(ws)
    got = topic_rows(ws)
    assert len(got) == 40 and got[0] == full[0] and "t001/" not in "".join(got) and got[-2] == full[69]
    assert got[-1] == "- 31 more topics. Look here when no line above fits → `orbital/topics/_all.md`"
    assert get(topics.all_path(ws)).splitlines() == ["* " + ln[2:] for ln in full]
    assert topics.index_tokens(ws, got) <= head + 1050
    was = index(ws)
    restart(ws)
    topic_move.settle(ws)
    assert index(ws) == was and topics.topic_names(ws)[0] == "t000" and not topics.read_page(ws, topics.TRAY).notes
    for i in range(1, 35):
        shutil.rmtree(topics.topic_dir(ws, f"t{i:03}"))
    topics.reconcile(ws)
    assert len(topic_rows(ws)) == 36 and "_all.md" not in index(ws) and not os.path.exists(topics.all_path(ws))


def test_the_pointer_has_room_when_titles_alone_are_too_much(ws, monkeypatch):
    limit = topics.index_tokens(ws, []) + 200
    monkeypatch.setattr(topics, "INDEX_TOKENS", limit)
    for i in range(60):
        topic(ws, f"t{i:03}", a=f"- Fact {i}\n  <!--mem id:a{i} created:2026-01-01-->\n")
    topics.reconcile(ws)
    got = topic_rows(ws)
    assert "more topics" in got[-1] and 5 < len(got) < 60 and topics.index_tokens(ws, got) <= limit
    # An index that is not text still leads to all of them.
    put(ws, "INDEX.md", b"- caf\xe9 \xff\n", sub="")
    os.remove(topics.all_path(ws))
    from agent_os.agent import topic_views
    topics.refresh(ws)
    assert "more topics" in topic_views.index_lines(ws)[-2] and os.path.exists(topics.all_path(ws))


def test_what_is_put_into_a_built_list_is_a_note_and_its_rows_never_are(many):
    put(many, "t01/_topic.md", HEAD.replace("title:", "list-one: Before one\ntitle:"))
    for k in range(1, 4):
        b = next(b for b in topics.read_page(many, "t01").notes if b.id == f"n1-{k}")
        topics.change_note(many, "t01", b, topics.set_labels(b.lines, {"part": "one"}))
    topic_move.first_use(many)
    part = os.path.join(topics.topic_dir(many, "t01"), "_list-one.md")
    assert get(part).count("* Fact 1.") == 3 and "- Before one (3 notes). → `_list-one.md`" in listing(many, "t01")
    assert not topics.read_page(many, topics.TRAY).notes
    with open(part, "a", encoding="utf-8") as f:
        f.write("- Put in a part by mistake\n")
    put(many, "t02/_list-odd.md", "- Put in a list nobody has\n")
    put(many, "_all.md", "- Before thing 1. → `orbital/topics/t01/_list.md`\n- Put in the list of all\n")
    topic_move.first_use(many)
    want = {"Put in a part by mistake", "Put in a list nobody has", "Put in the list of all"}
    assert set(texts(many, topics.TRAY)) == want
    assert "mistake" not in get(part) and not os.path.exists(os.path.join(topics.topic_dir(many, "t02"), "_list-odd.md"))
    restart(many)
    topic_move.first_use(many)
    assert set(texts(many, topics.TRAY)) == want and not os.path.exists(topics.all_path(many))


def test_the_history_and_other_projects_know_which_files_are_built(ws, monkeypatch):
    from agent_os.agent.tools import _path_utils
    from agent_os.history import rules
    monkeypatch.setattr(topics, "ENABLED", True)
    topics.update_state(ws, adopted="x")
    root = os.path.realpath(ws)
    for rel in ("releasing/_list.md", "releasing/_list-one.md", "_all.md", "releasing/_topic.md", "releasing/a.md"):
        put(ws, rel, "- One\n")
    assert rules.list_topic_pages(ws) == ["orbital/topics/releasing/_topic.md", "orbital/topics/releasing/a.md"]
    paths = _path_utils.memory_file_paths(root)
    for rel in ("releasing/_list.md", "releasing/_list-one.md", "_all.md"):
        path = os.path.join(topics.topics_dir(root), *rel.split("/"))
        assert path in paths and _path_utils.is_memory_file(path, root) and _path_utils.topic_refusal(path, root)
        assert rules.is_denied("orbital/topics/" + rel)
