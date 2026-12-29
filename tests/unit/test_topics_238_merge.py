"""Spec 238: the root names the folder once, topics join by subject, and a
first list stays under its limit."""
import re

import pytest

from agent_os.agent import memory_entries, topic_move, topic_tidy, topic_views, topics
from tests.unit.test_topics_tidy import big_topic, get, in_part, put, rows, run, started
from tests.unit.topic_standin import compared, inventory, restart


@pytest.fixture
def ws(tmp_path):
    return started(str(tmp_path))


def make(ws, *names, **labels):
    """Topics with one note each and nothing left to compare."""
    ids = [i for n in names for i in topics.add_notes(
        ws, n, [topics.make_note(f"Fact {n}", **labels)], title=n.title(), when=f"Before {n}")]
    compared(ws, ids)
    topics.reconcile(ws)
    return ids


def joined(into, *others, when="Before all of it"):
    return {"into": into, "from": list(others), "title": "Joined", "when": when}


# --- A. the address once ------------------------------------------------------

def test_the_start_names_the_topics_folder_once_and_a_change_keeps_whole_paths(ws):
    put(ws, "INDEX.md", "# INDEX\n\n- Look → `orbital/skills/x/SKILL.md`\n")
    make(ws, "flying", "strings")
    root = topics.shown_path(topics.topics_dir(ws))
    before = topic_views.collect(ws)
    text = topic_views.start_text(ws, before)
    assert f"## Topics: before you start, open `{root}/<name>/_list.md` for the line that matches\n" in text
    assert "- Before flying. → `flying`\n- Before strings. → `strings`" in text and topics.TOPICS_HEADING not in text
    assert f"`{topics.shown_path(ws)}/orbital/skills/x/SKILL.md`" in text
    assert f"- Before flying. → `{root}/flying/_list.md`" in before["index"]             # what later sends compare
    assert "- Before flying. → `orbital/topics/flying/_list.md`" in get(ws, "INDEX.md")
    assert topic_views.change_text(before, topic_views.collect(ws)) == ""
    make(ws, "kites")
    changed = topic_views.change_text(before, topic_views.collect(ws))
    assert f"- Before kites. → `{root}/kites/_list.md`" in changed and "No longer in the index" not in changed


def test_the_limit_is_about_what_an_agent_reads(ws):
    make(ws, "flying", "strings")
    lines = list(topics.topic_lines(ws).values())
    text = topic_views.start_text(ws, topic_views.collect(ws))
    shown = text[text.index("## Topics:"):text.index("`strings`") + len("`strings`")]
    assert topics.index_tokens(ws, lines) == memory_entries.est_tokens(shown)


def test_lines_an_earlier_build_cut_to_titles_get_their_moment_back(ws):
    make(ws, "flying")
    put(ws, "INDEX.md", get(ws, "INDEX.md").replace("- Before flying.", "- Flying."))
    restart(ws)
    topic_move.first_use(ws)
    assert "- Before flying. → `orbital/topics/flying/_list.md`" in get(ws, "INDEX.md")


# --- B. the join ----------------------------------------------------------------

def test_joining_is_asked_at_every_ten_more_topics(ws):
    names = [f"t{i:02}" for i in range(26)]
    make(ws, *names[:9])
    assert topic_tidy.next_job(ws) is None
    make(ws, names[9])
    assert run(ws, {"join": [joined("t00", "t01", "t02")]}) == ("index:join", True)
    assert len(topics.topic_names(ws)) == 8 and topics.read_state(ws)["joined_at"] == 8
    make(ws, *names[10:19])
    assert topic_tidy.next_job(ws) is None
    make(ws, names[19])
    assert run(ws, {"join": []}) == ("index:join", True)                                    # an empty answer counts too
    assert topics.read_state(ws)["joined_at"] == 18 and topic_tidy.next_job(ws) is None


def test_the_mark_of_the_build_before_does_not_stop_the_question(ws):
    make(ws, *(f"t{i}" for i in range(10)))
    topics.update_state(ws, index_done=[69, 3775])
    assert run(ws, {"join": []}) == ("index:join", True)
    assert topics.read_state(ws)["index_done"] == [69, 3775]


def test_no_question_without_two_topics_that_can_join(ws, monkeypatch):
    monkeypatch.setattr(topic_tidy, "JOIN_EVERY", 2)
    make(ws, "a", "mine")
    put(ws, "topics/mine/by-me.md", "Text of my own, no note.\n")
    topics.reconcile(ws)
    assert topic_tidy.next_job(ws) is None


def test_a_join_whose_when_line_would_be_cut_is_not_made(ws, monkeypatch):
    monkeypatch.setattr(topic_tidy, "JOIN_EVERY", 4)
    make(ws, *"abcd")
    long, fits = "Before " + "x" * 234, "Before " + "x" * 233
    assert len(long) == 241
    assert run(ws, {"join": [joined("a", "b", when=long), joined("c", "d", when=fits)]}) == ("index:join", True)
    assert topics.topic_names(ws) == ["a", "b", "c"]
    assert topics.read_page(ws, "a").when == "Before a" and topics.read_page(ws, "c").when == fits


def test_divided_topics_join_and_their_part_names_stay_behind(ws, monkeypatch):
    """A part of the same name in the other topic means something else."""
    monkeypatch.setattr(topic_tidy, "JOIN_EVERY", 2)
    ids = big_topic(ws, monkeypatch)
    run(ws, {"new_parts": [{"name": "two", "when": "Before two"}], "notes": {i: "two" for i in ids[:10]}})
    topics.retire(ws, ids[0])
    mine, theirs = topics.add_notes(ws, "other", [topics.make_note("Mine", part="two"), topics.make_note("Loose")],
                                    title="Other", when="Before other")
    put(ws, "topics/other/_topic.md", get(ws, "topics/other/_topic.md").replace("title:", "list-two: Before their two\ntitle:"))
    compared(ws, [mine, theirs])
    topics.reconcile(ws)
    before = inventory(ws)
    assert run(ws, {"join": [joined("other", "big")]}) == ("index:join", True)
    assert topics.topic_names(ws) == ["other"] and inventory(ws) == before
    assert in_part(ws, "other", "two") == {mine} and len(rows(ws, "other", "_list-two.md")) == 1
    assert "part" not in topics.read_history(ws, "other").notes[0].fields
    assert topic_tidy.next_job(ws).key == "divide:other"                                     # it is over the limit now


# --- C. see-also rows --------------------------------------------------------------

def test_see_also_rows_fill_what_is_left_of_the_first_list_the_newest_first(ws, monkeypatch):
    monkeypatch.setattr(topics, "LIST_TOKENS", 400)
    make(ws, "ci")
    topics.add_notes(ws, "other", [topics.make_note(f"Goes along {i:02} " + "x" * 60, also="ci", created=f"2026-01-{i:02}",
                                                    touched=f"2026-01-{i:02}") for i in range(1, 31)],
                     title="Other", when="Before other")
    topics.add_notes(ws, "ci", [topics.make_note("Old one")])
    topics.retire(ws, next(b.id for b in topics.read_page(ws, "ci").notes if b.text == "Old one"))
    topics.reconcile(ws)
    text = get(ws, "topics/ci/_list.md")
    lines = text.splitlines()
    shown = [int(m.group(1)) for ln in lines if (m := re.match(r"- Goes along (\d+)", ln))]
    assert shown == list(range(30, 30 - len(shown), -1)) and 3 < len(shown) < 30
    assert lines[0].startswith("- Fact ci") and lines[-2] == "- Replaced notes of this topic → `../history/ci.md`"
    assert lines[-1] == (f'* Not shown here: {30 - len(shown)} more from other topics; find them with grep '
                         '"also:.*ci" in the topics folder')
    assert memory_entries.est_tokens(text) <= 400 < memory_entries.est_tokens(text) + 40
    found = [b for b in topics.read_page(ws, "other").notes if re.search("also:.*ci", b.raw)]
    assert len(found) == 30
    # Orbital's own line is no note somebody put there.
    was = inventory(ws)
    put(ws, "topics/ci/_list.md", text + "\n")
    restart(ws)
    topic_move.first_use(ws)
    topic_move.first_use(ws)
    assert inventory(ws) == was and get(ws, "topics/ci/_list.md") == text


def test_the_whole_first_list_without_see_also_rows_starts_a_division(ws, monkeypatch):
    warnings = [topics.make_note(f"Never {i} " + "x" * 100, before="tagging") for i in range(6)]
    make(ws, "ci", "other")
    ids = topics.add_notes(ws, "ci", [*warnings, *(topics.make_note(f"{n} " + "x" * 100) for n in ("One", "Two"))])
    topics.add_notes(ws, "other", [topics.make_note(f"Along {i} " + "x" * 100, also="ci") for i in range(20)])
    topics.reconcile(ws)
    size = topics.table(ws).shelves["ci"].size
    monkeypatch.setattr(topics, "LIST_TOKENS", int(size) + 1)
    assert not list(topic_tidy._divide_jobs(ws, "ci"))
    monkeypatch.setattr(topics, "LIST_TOKENS", int(size) - 1)
    job, = topic_tidy._divide_jobs(ws, "ci")
    assert job.key == "divide:ci" and f"[{ids[6]}]" in job.prompt and f"[{ids[0]}]" not in job.prompt
    # With rules and warnings alone nothing can be moved to a part.
    topics.drop_notes(ws, "ci", [b for b in topics.read_page(ws, "ci").notes if not b.fields.get("before")])
    monkeypatch.setattr(topics, "LIST_TOKENS", 50)
    assert not list(filter(None, topic_tidy._divide_jobs(ws, "ci")))


def test_no_question_offers_a_second_topic_as_a_matter_of_course(ws):
    topics.add_notes(ws, topics.TRAY, [topics.make_note(f"Note {i}") for i in range(10)])
    assert topic_tidy.next_job(ws).prompt.count(topic_tidy._ALSO) == 1
    assert "needs it too" not in topic_tidy._FILE_FORM


# --- after the review ----------------------------------------------------------------

def test_a_topic_that_was_joined_away_is_not_offered_again(ws):
    names = [f"t{i}" for i in range(10)]
    make(ws, *names)
    planned = [{"name": n, "title": n.title(), "when": f"Before {n}"} for n in [*names, "later"]]
    topics.update_state(ws, plan=planned)
    assert run(ws, {"join": [joined("t0", "t1", "t2")]}) == ("index:join", True)
    known = [k["name"] for k in topic_tidy._known_topics(ws)]
    assert known == ["t0", *names[3:], "later"]                                              # a planned one still is
    ids = topics.add_notes(ws, topics.TRAY, [topics.make_note(f"Note {i}") for i in range(10)])
    job = topic_tidy.next_job(ws)
    assert job.key == "tray" and "t0: " in job.prompt and "t1: " not in job.prompt
    run(ws, {"notes": {i: {"topic": "t1"} for i in ids}})
    assert topics.topic_names(ws) == ["t0", *names[3:]]


def test_a_join_that_is_undone_keeps_the_plan(ws, monkeypatch):
    make(ws, *(f"t{i}" for i in range(10)))
    planned = [{"name": "t1", "title": "T1", "when": "Before t1"}]
    topics.update_state(ws, plan=planned)
    monkeypatch.setattr(topic_tidy, "_wrong", lambda *a: "something")
    assert run(ws, {"join": [joined("t0", "t1")]}) == ("index:join", False)
    assert topics.read_state(ws)["plan"] == planned and len(topics.topic_names(ws)) == 10


@pytest.mark.parametrize("above", ["my orbital", "orbital", "项目 orbital"])
def test_a_folder_above_the_project_may_be_called_orbital(tmp_path, above):
    ws = started(str(tmp_path / above / "app"))
    put(ws, "INDEX.md", "# INDEX\n\n- Look → `orbital/skills/x/SKILL.md`\n")
    put(ws, "PROJECT_STATE.md", "# State\n\n" + "".join(f"- Work {i} in orbital/x.md {'word ' * 40}\n" for i in range(60)))
    put(ws, "../CLAUDE.md", "Be kind.\n")
    make(ws, "flying")
    root = topics.shown_path(ws)
    text = topic_views.start_text(ws, topic_views.collect(ws))
    assert f"open `{root}/orbital/topics/<name>/_list.md`" in text and "- Before flying. → `flying`" in text
    assert f"`{root}/orbital/skills/x/SKILL.md`" in text and f"`{root}/CLAUDE.md`" in text
    assert f" in {root}/orbital/PROJECT_STATE.md; read it" in text and f"in {root}/orbital/x.md" in text
    assert text.count(root) == text.count(topics.shown_path(str(tmp_path)))                  # no path inside a path
    assert topics.absolute(text, ws) == text


def test_rules_and_warnings_of_other_topics_are_the_last_to_be_hidden(ws, monkeypatch):
    monkeypatch.setattr(topics, "LIST_TOKENS", 400)
    make(ws, "ci")
    old = {"also": "ci", "created": "2026-01-01", "touched": "2026-01-01"}
    topics.add_notes(ws, "other", [topics.make_note("Never on Fridays", kind="rule", **old),
                                   topics.make_note("It breaks the build", before="tagging", **old),
                                   *(topics.make_note(f"Along {i} " + "x" * 60, also="ci") for i in range(30))],
                     title="Other", when="Before other")
    topics.reconcile(ws)
    lines = rows(ws, "ci")
    assert [ln.split(" →")[0] for ln in lines[1:3]] == ["- Never on Fridays", "- It breaks the build"]
    assert lines[3].startswith("- Along") and lines[-1].startswith("* Not shown here: ")
    # A rule stands there also when the topic's own notes leave no room.
    topics.add_notes(ws, "ci", [topics.make_note(f"Own {i} " + "x" * 100) for i in range(20)])
    lines = rows(ws, "ci")
    assert any("Never on Fridays" in ln for ln in lines) and not any("It breaks" in ln for ln in lines)
    assert lines[-1].startswith("* Not shown here: 31 more")
    topics.drop_notes(ws, "other", [b for b in topics.read_page(ws, "other").notes if b.fields.get("kind") != "rule"])
    assert "Never on Fridays" in rows(ws, "ci")[-1]                                          # nothing is hidden: no such line


def test_a_list_long_from_warnings_is_not_asked_about_for_a_few_other_notes(ws, monkeypatch):
    monkeypatch.setattr(topics, "LIST_TOKENS", 400)
    make(ws, "ci")
    ids = topics.add_notes(ws, "ci", [topics.make_note(f"Never {i} " + "x" * 100, before="tagging") for i in range(20)]
                          + [topics.make_note("One"), topics.make_note("Two")])
    compared(ws, ids)
    topics.reconcile(ws)
    assert topics.table(ws).shelves["ci"].size > 400 and topic_tidy.next_job(ws) is None
    ids = topics.add_notes(ws, "ci", [topics.make_note(f"Plain {i} " + "x" * 100) for i in range(4)])
    compared(ws, ids)
    assert topic_tidy.next_job(ws).key == "divide:ci"


def test_the_size_mark_of_the_build_before_is_not_compared(ws, monkeypatch):
    """It was measured with the full paths."""
    monkeypatch.setattr(topics, "INDEX_LINES", 2)
    put(ws, "INDEX.md", "# INDEX\n\n- `src/` — the code\n- `web/` — the pages\n")
    make(ws, "flying")
    topics.update_state(ws, files_done=[3, 9999])
    assert run(ws, {"move": {}}) == ("index:files", True)
    assert topic_tidy.next_job(ws) is None


def test_the_join_mark_goes_down_with_the_topics(ws):
    make(ws, *(f"t{i:02}" for i in range(12)))
    topics.update_state(ws, joined_at=40)
    assert topic_tidy.next_job(ws) is None and topics.read_state(ws)["joined_at"] == 12
    make(ws, *(f"u{i}" for i in range(9)))
    assert topic_tidy.next_job(ws) is None
    make(ws, "last")
    assert topic_tidy.next_job(ws).key == "index:join"
