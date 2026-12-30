"""Spec 238, D: a remove in a record takes out the note it names, as that note
is now, and never one the same record added or kept."""
import os

import pytest

from agent_os.agent import record_reply, topics
from tests.unit.test_topics_tidy import get, put, started


@pytest.fixture
def ws(tmp_path):
    ws = started(str(tmp_path))
    topics.add_notes(ws, "flying", [topics.make_note("Port is 8000", id="port"), topics.make_note("Other", id="other")],
                     title="Flying", when="Before flying")
    topics.add_notes(ws, "kites", [topics.make_note("K", id="k")], title="Kites", when="Before kites")
    topics.reconcile(ws)
    return ws


def do(ws, *blocks, users=()):
    record = record_reply.parse(ws, "<orbit-record>\n" + "\n".join(blocks) + "\n</orbit-record>")
    return record_reply.apply(ws, record, session_id="s", agent="codex", user_texts=users)


def block(verb, topic, text):
    return f'<{verb} path="orbital/topics/{topic}/">\n{text}\n</{verb}>'


def live(ws):
    return sorted((p.name, *(ln.strip(" -") for ln in b.content_lines)) for p in topics.pages(ws) for b in p.notes)


def test_a_note_moved_to_another_topic_is_never_taken_out_of_the_only_one(ws):
    before = live(ws)
    form = block("add", "kites", "- Port is 8000\n  kind: fact"), block("remove", "flying", "- Port is 8000")
    done = do(ws, *form)
    assert live(ws) == before and (done.added, done.removed) == (0, 0)
    assert done.notes == ["id:port says what this record adds; nothing was taken out"]


@pytest.mark.parametrize("replaces", ["", "\n  replaces: - Port is 8000"])
def test_the_new_note_with_the_old_first_line_stays(ws, replaces):
    form = (block("add", "flying", "- Port is 8000\n  only on Mondays\n  kind: fact" + replaces),
            block("remove", "flying", "- Port is 8000"))
    want = [("flying", "Other"), ("flying", "Port is 8000", "only on Mondays"), ("kites", "K")]
    do(ws, *form)
    assert live(ws) == want and [b.id for b in topics.read_history(ws, "flying").notes] == ["port"]
    do(ws, *form)                                          # a record that is applied again
    assert live(ws) == want


def test_a_note_edited_on_disk_is_known_by_its_new_line_only(ws):
    was = get(ws, "topics/flying/port.md")
    put(ws, "topics/flying/port.md", was.replace("Port is 8000", "Port is 9000 since the move"))
    before = live(ws)
    done = do(ws, block("remove", "flying", "- Port is 8000"))
    assert live(ws) == before and done.removed == 0 and "nothing was taken out" in done.notes[0]
    assert do(ws, block("remove", "flying", "- Port is 9000 since the move")).removed == 1
    assert live(ws) == [("flying", "Other"), ("kites", "K")]


@pytest.mark.parametrize("topic, line", [("kites", "- Port is 8000"), ("kites", "- id:port"), ("nowhere", "- Port is 8000"),
                                         ("flying", "- Port is 8000 (windows)")])
def test_only_the_named_note_of_the_named_topic_leaves(ws, topic, line):
    before = live(ws)
    done = do(ws, block("remove", topic, line))
    assert live(ws) == before and done.removed == 0 and "nothing was taken out" in done.notes[0]


def test_the_topic_decides_between_two_notes_with_the_same_line(ws):
    topics.add_notes(ws, "kites", [topics.make_note("Port is 8000", ["  for kites"], id="theirs")])
    assert do(ws, block("remove", "kites", "- Port is 8000")).removed == 1
    assert live(ws) == [("flying", "Other"), ("flying", "Port is 8000"), ("kites", "K")]


@pytest.mark.parametrize("replaces", [False, True])
def test_a_history_file_that_cannot_be_written_stops_only_that_note(ws, replaces):
    path = put(ws, "topics/history/flying.md", "- café\n".encode("latin-1"))
    form = block("add", "kites", "- Port is 9000\n  kind: fact\n  replaces: - Port is 8000") if replaces else \
        block("remove", "flying", "- Port is 8000")
    done = do(ws, form, '<rule covers="style">Always use tabs</rule>', users=["Always use tabs"])
    assert ("flying", "Port is 8000") in live(ws) and any("cannot be written" in n for n in done.notes)
    assert "Always use tabs" in get(ws, "instructions/user_directives.md")
    with open(path, "rb") as f:
        assert f.read() == "- café\n".encode("latin-1")
    assert not topics.read_state(ws).get("retiring") and os.path.isfile(topics.page_path(ws, "flying"))
