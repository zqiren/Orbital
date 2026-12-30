"""A project a development build left with one file per topic becomes topic
folders at its first use (agent/topic_pages.py)."""
import os
import threading
from collections import Counter

import pytest

from agent_os.agent import memory_entries, topic_move, topics
from agent_os.daemon_v2.topic_keeper import TopicKeeper

OLD_LINE = "The notes of this file are in the topic files now; `orbital/INDEX.md` says which."
CI = ("---\nformat: 1\ntitle: CI\nwhen: Before changing CI\ngroup: Building\n---\n\nWords of my own.\n\n"
      "- Always ask first\n  <!--mem id:ask created:2026-01-01 kind:rule odd:x-->\n\n## Old heading\n"
      "- Runner is macos-14\n  <!--mem id:run created:2026-01-02 also:releasing-->\n  - with  detail\n- No id yet\n\n"
      "<!--links:start (built by Orbital)-->\nSee also:\n* Tag last → `releasing.md` in this folder\n"
      "* Replaced notes of this topic → `history/ci.md` in this folder\n<!--links:end-->\n")
RELEASING = "---\nformat: 1\ntitle: Releasing\nwhen: Before a release\n---\n\n- Tag last\n  <!--mem id:tag also:ci-->\n"
REGION = ["<!--topics:start (built by Orbital from the topic files)-->", "## Topics: open the file before you start",
          "- Building: CI; Releasing → `orbital/topics/_group-building.md`", "<!--topics:end-->"]
IDS = {"ask": 1, "run": 1, "no-id-yet": 1, "tag": 1, "by-an-agent": 1, "loose": 1, "gone": 1, "unsorted": 1}


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr(topic_move, "_used", set())
    build(str(tmp_path / "p"))
    return str(tmp_path / "p")


def build(ws):
    for rel, text in {
            "topics/ci.md": CI, "topics/releasing.md": RELEASING, "topics/_group-building.md": "# Building\n",
            "topics/Plain page.md": "- By an agent\n  <!--mem id:by-an-agent-->\n",
            "topics/_tray.md": "- Loose\n  <!--mem id:loose-->\n",
            "topics/history/ci.md": "- Gone\n  <!--mem id:gone-->\n",
            "INDEX.md": "# INDEX\n\n- `web/` — the pages\n\n" + "\n".join(REGION) + "\n",
            "LESSONS.md": f"# LESSONS\n\n{OLD_LINE}\n",
            "DECISIONS.md": "# DECISIONS\n\n- Unsorted\n  <!--mem id:unsorted created:2026-01-01-->\n"}.items():
        path = os.path.join(ws, "orbital", *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    topics.update_state(ws, format=1, adopted="2026-12-26", backup="backups/before-topics-1", told=True,
                        region=REGION, pending={"DECISIONS.md": ["unsorted"]})


def files(ws):
    """Every file by its path from ``orbital/``, with "/" on every system."""
    root = os.path.join(ws, "orbital")
    return {os.path.relpath(os.path.join(b, n), root).replace(os.sep, "/"): open(os.path.join(b, n), "rb").read()
            for b, _d, names in os.walk(root) for n in names}


def ids(ws):
    """How often each note id stands in the project, pages and folders alike."""
    return Counter(b.id for rel, raw in files(ws).items()
                   if rel.endswith(".md") and not rel.startswith("backups/")
                   and rel != "INDEX.md" and not rel.endswith(("/_topic.md", "/_list.md"))
                   for b in topics.parse_page(raw, rel, rel).notes)


def restart(ws):
    topic_move._used.clear()
    topic_move.first_use(ws)


def assert_backup(ws, was):
    now, backup = files(ws), topics.read_state(ws)["backup"]
    assert {k[len(backup) + 1:]: v for k, v in now.items() if k.startswith(backup + "/")} == \
        {k: v for k, v in was.items() if k.endswith(".md")}


def assert_converted(ws):
    folder = os.path.join(ws, "orbital", "topics")
    assert sorted(n for n in os.listdir(folder) if not n.endswith(".tmp")) == \
        ["Plain page", "_tray.md", "ci", "history", "releasing"]
    assert ids(ws) == IDS
    ci = topics.read_page(ws, "ci")
    assert (ci.title, ci.when, ci.fields["format"], "group" in ci.fields) == ("CI", "Before changing CI", "2", False)
    assert ci.body.strip() == "Words of my own."
    index = topics.read_state(ws)["region"]
    assert "- Before changing CI. → `orbital/topics/ci/_list.md`" in index and not any("_group-" in ln for ln in index)
    text = files(ws)["INDEX.md"].decode()
    assert "`web/`" in text and "_group-" not in text
    assert topic_move.pending(ws) == {"DECISIONS.md": ["unsorted"]}


def test_first_use_puts_every_note_in_a_folder_once_and_keeps_a_copy(ws):
    was = files(ws)
    topic_move.first_use(ws)
    assert_converted(ws)
    assert_backup(ws, was)
    ci = topics.read_page(ws, "ci")
    assert ci.notes[0].id == "ask" and "odd:x" in ci.notes[0].raw
    assert "  - with  detail" in next(b for b in ci.notes if b.id == "run").lines
    now = files(ws)
    assert b"Tag last" in now["topics/ci/_list.md"] and b"history/ci.md" in now["topics/ci/_list.md"]
    assert topic_move.MOVED_LINE.encode() in now["LESSONS.md"]


def test_a_second_run_changes_nothing(ws):
    topic_move.first_use(ws)
    assert_converted(ws)
    now = files(ws)
    topic_move.first_use(ws)
    restart(ws)
    assert files(ws) == now


def test_a_kill_after_any_write_loses_and_doubles_nothing(ws, tmp_path, monkeypatch):
    """``KeyboardInterrupt`` passes every ``except Exception``, as a kill does."""
    steps, stop_at = 0, -1

    def step(real):
        def call(*a, **k):
            nonlocal steps
            if steps == stop_at:
                raise KeyboardInterrupt
            steps += 1
            return real(*a, **k)
        return call
    monkeypatch.setattr(topics, "_write_bytes", step(topics._write_bytes))
    monkeypatch.setattr(memory_entries, "_atomic_write", step(memory_entries._atomic_write))
    monkeypatch.setattr(os, "rename", step(os.rename))
    real_remove = os.remove
    counted = step(real_remove)
    monkeypatch.setattr(os, "remove", lambda p, *a, **k: (real_remove if str(p).endswith(".tmp") else counted)(p, *a, **k))
    done = False
    while not done:
        stop_at += 1
        again = str(tmp_path / f"k{stop_at}")
        limit, stop_at = stop_at, -1
        build(again)
        was = files(again)
        steps, stop_at = 0, limit
        try:
            topic_move.first_use(again)
            done = True
        except KeyboardInterrupt:
            assert set(ids(again)) >= set(IDS) - {"no-id-yet"}, limit
        stop_at = -1
        restart(again)
        assert_converted(again)
        assert_backup(again, was)
        now = files(again)
        restart(again)
        assert files(again) == now, limit
        stop_at = limit
    assert stop_at > 15


def test_a_note_saved_on_a_page_during_the_change_is_kept(ws, monkeypatch):
    path = os.path.join(ws, "orbital", "topics", "releasing.md")
    real, wrote = topics.add_notes, []

    def add(w, name, *a, **k):
        out = real(w, name, *a, **k)
        if name == "releasing" and not wrote:
            wrote.append(1)
            with open(path, "a", encoding="utf-8") as f:
                f.write("- Just now\n  <!--mem id:just-now-->\n")
        return out
    monkeypatch.setattr(topics, "add_notes", add)
    topic_move.first_use(ws)
    assert ids(ws) == {**IDS, "just-now": 1} and not os.path.exists(path)


def test_notes_recorded_meanwhile_wait_for_the_same_lock(ws, monkeypatch):
    real, seen, others = topics._remove, [], []

    def remove(*a, **k):
        if not others:
            t = threading.Thread(target=lambda: seen.append(
                topics.add_notes(ws, "ci", [topics.make_note("From a round", id="round")])))
            t.start()
            others.append(t)
            t.join(0.2)
            assert not seen
        return real(*a, **k)
    monkeypatch.setattr(topics, "_remove", remove)
    topic_move.first_use(ws)
    others[0].join()
    assert ids(ws) == {**IDS, "round": 1}


def test_a_folder_of_that_name_keeps_its_own_notes_too(ws):
    """The build before this one hid the pages, so a new note may have made one."""
    topics.add_notes(ws, "ci", [topics.make_note("Newer", id="newer"), topics.make_note("Other words", id="run")],
                     title="Newer CI", when="Before CI")
    topic_move.first_use(ws)
    got = {topics.words(b) for b in topics.read_page(ws, "ci").notes}
    assert got == {"Newer", "Other words", "Always ask first", "Runner is macos-14 - with detail", "No id yet"}
    assert "Words of my own." in topics.read_page(ws, "ci").body


def test_a_page_that_may_not_be_rewritten_stays(ws):
    path = os.path.join(ws, "orbital", "topics", "newer.md")
    with open(path, "wb") as f:
        f.write(b"---\nformat: 3\n---\n- x\n")
    topic_move.first_use(ws)
    with open(path, "rb") as f:
        assert f.read() == b"---\nformat: 3\n---\n- x\n"
    assert set(topics.topic_names(ws)) == {"Plain page", "ci", "releasing"}


def test_without_a_copy_nothing_changes(ws, monkeypatch):
    def full(_ws):
        raise topic_move.MoveFailed("disk full")
    was = files(ws)
    monkeypatch.setattr(topic_move, "back_up", full)
    topic_move.first_use(ws)
    assert files(ws) == was


def test_the_pages_are_copied_when_they_are_all_there_is(ws):
    for f in ("INDEX.md", "LESSONS.md", "DECISIONS.md"):
        os.remove(os.path.join(ws, "orbital", f))
    was = files(ws)
    topic_move.first_use(ws)
    assert_backup(ws, was)


def test_the_chat_says_it_once_with_the_line_of_an_upgrade(ws):
    import asyncio

    from tests.unit.test_topics_keeper import Manager, StandIn
    os.remove(os.path.join(ws, "orbital", "DECISIONS.md"))        # no old note left for a model to sort
    topic_move.first_use(ws)
    am = Manager(ws, keyed=False, model=StandIn(1))

    async def rounds():
        keeper = TopicKeeper(am)
        for _ in range(2):
            keeper.after_round("p", "s")
            while am._background_tasks:
                await asyncio.gather(*am._background_tasks)
    asyncio.run(rounds())
    row, = am.rows
    folder = f"orbital/{topics.read_state(ws)['backup']}"
    assert row["_meta"] == {"event": "memory_tidy", "outcome": "topics_started", "backup": folder}
    assert row["content"] == f"Organizing this project's memory by topic. A full copy is in {folder}."
    assert am.asked == []
