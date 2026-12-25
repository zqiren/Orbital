"""Keeping topic pages in shape and moving an old project's notes to them
(agent_os/agent/topic_tidy.py, topic_move.py). The model is a stand-in."""
import asyncio
import json
import os
import random

import pytest

from agent_os.agent import memory_entries, state_blocks, topic_move, topic_tidy, topics
from tests.unit.topic_standin import StandIn

ORBITAL = "orbital"


@pytest.fixture(autouse=True)
def switched_on(monkeypatch):
    monkeypatch.setattr(topics, "ENABLED", True)


def put(ws, rel, text):
    p = os.path.join(ws, ORBITAL, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(text if isinstance(text, bytes) else text.encode("utf-8"))
    return p


def get(ws, rel):
    with open(os.path.join(ws, ORBITAL, rel), encoding="utf-8") as f:
        return f.read()


EN = ("Never run {n} during a release. It deletes the cache; the next build then fails.",
      "**Check {n} first**: the port is often taken by the installed app",
      "The {n} test is slow: it starts a real process.")
ZH = ("发布前先检查 {n}。 否则 安装包 会打不开。", "不要在 {n} 上直接改文件；它每次都会重新生成。")


def old_project(ws, seed=0, live=24, gone=8, lines=EN):
    """DECISIONS / LESSONS and their archives as an older Orbital leaves them:
    sections, details, a loose paragraph, notes with and without an id."""
    r = random.Random(seed)
    n = 0

    def note(with_id=True):
        nonlocal n
        n += 1
        out = ["- " + r.choice(lines).format(n=f"thing-{seed}-{n}")]
        if with_id and r.random() < 0.8:
            out.append(f"  <!--mem id:n{n} created:2026-0{r.randint(1, 9)}-11 touched:2026-10-02 odd:x-->")
        for k in range(r.choice((0, 0, 1, 3))):
            out.append(f"  - detail {n}.{k} `a b`  and   more")
        return "\n".join(out)
    for f in topic_move.LIVE:
        rows = [f"# {f[:-3]}", ""]
        for s in range(3):
            rows += [f"## Section {s} {'发布' if lines is ZH else ''}", ""]
            rows += [note() for _ in range(live // 6)]
            rows += [""]
        rows += [f"A paragraph on its own in {f},", "over two lines.", "", "### A heading that is the whole note"]
        put(ws, f, "\n".join(rows) + "\n")
    for f, live_name in zip(topic_move.ARCHIVES, topic_move.LIVE):
        rows = [f"# {f} (archived entries, read-on-demand)", ""]
        first = topic_move.old_notes(ws, live_name)[0].id
        for k in range(gone // 2):
            rows += [f"## [replaced 2026-11-0{k + 1} by id:{first}]" if k % 2 and first else
                     f"## [archived 2026-11-0{k + 1}]", note(k % 3 != 0), ""]
        put(ws, f, "\n".join(rows))
    put(ws, "PROJECT_STATE.md", "# STATE\n\n- Doing it\n  <!--mem id:s1 created:2026-11-01 touched:2026-11-01-->\n")
    put(ws, "INDEX.md", "# INDEX\n\n- `src/` — the code\n- orbital/DECISIONS_ARCHIVE.md — 4 archived entries\n"
                        "- orbital/LESSONS_ARCHIVE.md — 4 archived entries\n")
    put(ws, "instructions/user_directives.md", "- Ask before publishing.\n")


def all_words(ws):
    return topic_tidy.inventory(ws)


def assert_nothing_lost(ws, notes):
    now = all_words(ws)
    lost = [n for n in notes if n not in now and not topic_tidy._halves_there(ws, n)]
    assert not lost


def drain(ws, model, limit=300):
    async def go():
        done = []
        for _ in range(limit):
            job = topic_tidy.next_job(ws)
            if job is None:
                return done
            done.append((job.key, await topic_tidy.run_job(ws, job, model)))
        raise AssertionError(f"never finishes: {done[-5:]}")
    return asyncio.run(go())


# --- moving an old project ---------------------------------------------------

@pytest.mark.parametrize("lines", [EN, ZH])
@pytest.mark.parametrize("seed", range(4))
def test_every_old_note_ends_up_on_a_page_word_for_word(tmp_path, seed, lines):
    ws = str(tmp_path)
    old_project(ws, seed, lines=lines)
    raw = {f: get(ws, f) for f in (*topic_move.LIVE, *topic_move.ARCHIVES)}
    assert topic_move.adopt(ws)
    notes = all_words(ws)
    for f, text in raw.items():                  # the first step kept every line
        topic_move.check_same_text(text, get(ws, f))
    jobs = drain(ws, StandIn(seed, bad_every=5))
    assert any(not ok for _k, ok in jobs)
    assert topic_move.pending(ws) == {}
    assert_nothing_lost(ws, notes)
    for f in topic_move.LIVE:
        assert topic_move.old_notes(ws, f) == [] and topic_move.MOVED_LINE in get(ws, f)
    ids = [b.id for name in (*topics.topic_names(ws), topics.TRAY) for b in topics.read_page(ws, name).notes]
    assert len(ids) == len(set(ids)) and None not in ids
    assert "_ARCHIVE.md" not in get(ws, "INDEX.md")
    # labels an older or newer Orbital put there are still there
    assert "odd:x" in "".join(get(ws, f"topics/{n}.md") for n in topics.topic_names(ws))


def test_the_backup_is_a_full_copy_and_a_second_try_uses_it_again(tmp_path, monkeypatch):
    ws = str(tmp_path)
    old_project(ws)
    raw = {f: get(ws, f) for f in (*topic_move.LIVE, *topic_move.ARCHIVES, "INDEX.md", "PROJECT_STATE.md")}
    with monkeypatch.context() as m:
        m.setattr(topic_move, "_canonical_file", lambda *a: (_ for _ in ()).throw(OSError("disk")))
        assert topic_move.adopt(ws) is False
        assert not topics.active(ws)
    assert {f: get(ws, f) for f in raw} == raw
    assert topic_move.adopt(ws)
    backups = os.listdir(os.path.join(ws, ORBITAL, "backups"))
    assert len(backups) == 1
    assert {f: get(ws, f"backups/{backups[0]}/{f}") for f in raw} == raw
    assert get(ws, f"backups/{backups[0]}/instructions/user_directives.md") == "- Ask before publishing.\n"


def test_the_backup_is_not_cleaned_up_with_the_tidy_backups(tmp_path):
    from agent_os.agent import memory_editor
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    before = os.listdir(os.path.join(ws, ORBITAL, "backups"))
    for _ in range(15):
        memory_editor.close_backup(os.path.join(ws, ORBITAL),
                                   memory_editor.backup_live_files(os.path.join(ws, ORBITAL)))
    assert set(before) <= set(os.listdir(os.path.join(ws, ORBITAL, "backups")))


def test_a_file_that_is_not_text_is_left_as_it_was(tmp_path):
    ws = str(tmp_path)
    old_project(ws)
    raw = b"# LESSONS\n\n- broken \x81\x8d\xff\xfe byte\n"
    put(ws, "LESSONS.md", raw)
    assert topic_move.adopt(ws)
    drain(ws, StandIn(1))
    with open(os.path.join(ws, ORBITAL, "LESSONS.md"), "rb") as f:
        assert f.read() == raw


def test_a_new_project_gets_the_layout_and_no_backup(tmp_path):
    ws = str(tmp_path)
    assert topic_move.adopt(ws)
    assert not os.path.exists(os.path.join(ws, ORBITAL, "backups"))
    assert topic_tidy.next_job(ws) is None


# --- stopped at any point ----------------------------------------------------

class Killed(BaseException):
    pass


def killed_after(monkeypatch, writes):
    """The process ends at the ``writes``-th change to a file: nothing after
    it happens, the undo included. Returns the count of changes so far."""
    count = [0]
    write, remove = memory_entries._atomic_write, os.remove

    def step(real):
        def change(*a, **k):
            count[0] += 1
            if count[0] > writes:
                raise Killed
            return real(*a, **k)
        return change
    monkeypatch.setattr(memory_entries, "_atomic_write", step(write))
    monkeypatch.setattr(os, "remove", step(remove))
    monkeypatch.setattr(topic_tidy, "_put_back", lambda *a: None)
    return count


def test_stopped_at_every_step_no_note_is_lost_and_the_next_start_finishes(tmp_path):
    stops = 0
    for n in range(400):
        ws = str(tmp_path / f"p{n}")
        old_project(ws, seed=3, live=12, gone=6)
        raw = {f: get(ws, f) for f in (*topic_move.LIVE, *topic_move.ARCHIVES)}
        with pytest.MonkeyPatch.context() as m:
            count = killed_after(m, n)
            try:
                topic_move.adopt(ws)
                drain(ws, StandIn(7, topics=3))
            except Killed:
                stops += 1
            finished = count[0] <= n
        if not topics.active(ws):
            for f, text in raw.items():
                topic_move.check_same_text(text, get(ws, f))
        assert topic_move.adopt(ws)
        want = [topics.words(b) for f, text in raw.items() for b in topic_move._entries(
            topics.parse_page(topic_move.canonical(text, set(), day="2026-01-01").encode(), f, ""))]
        assert_nothing_lost(ws, want)
        drain(ws, StandIn(n, topics=3))
        assert_nothing_lost(ws, want)
        assert topic_move.pending(ws) == {}
        counts = {}
        for name in (*topics.topic_names(ws), topics.TRAY):
            for b in topics.read_page(ws, name).notes:
                key = (b.fields.get("split_from"), topics.words(b))
                counts[key] = counts.get(key, 0) + 1
        assert not [w for w, c in counts.items() if c > 1]        # no copy stays behind
        if finished:
            break
    assert finished and stops > 25


def test_stopped_at_every_step_of_splitting_joining_and_grouping(tmp_path, monkeypatch):
    monkeypatch.setattr(topic_tidy, "PAGE_TOKENS", 260)
    monkeypatch.setattr(topic_tidy, "INDEX_LINES", 5)
    monkeypatch.setattr(topic_tidy, "TRAY_SORT_AT", 4)
    kinds, stops = set(), 0
    for n in range(0, 600, 3):
        ws = started(str(tmp_path / f"p{n}"))
        topics.add_notes(ws, "big", [topics.make_note(f"Big fact {i} " + "word " * 40) for i in range(12)],
                         title="Big", when="Before big things")
        for i in range(5):
            topics.add_notes(ws, f"small{i}", [topics.make_note(f"Small fact {i}")], title=f"S{i}", when=f"Before {i}")
        tray(ws, 6)
        topics.reconcile(ws)
        want = all_words(ws)
        with pytest.MonkeyPatch.context() as m:
            count = killed_after(m, n)
            try:
                kinds |= {k.split(":")[0] + ":" + k.split(":")[1] if k.startswith("index") else k.split(":")[0]
                          for k, ok in drain(ws, StandIn(n)) if ok}
            except Killed:
                stops += 1
        topic_move.settle(ws)
        assert want <= all_words(ws)
        seen = [topics.words(b) for name in (*topics.topic_names(ws), topics.TRAY)
                for b in topics.read_page(ws, name).notes]
        assert len(seen) == len(set(seen))
        if count[0] <= n:
            break
    assert stops > 15 and {"tray", "split", "index:join", "index:group"} <= kinds


# --- others writing the old files -------------------------------------------

def test_what_an_older_orbital_or_an_open_chat_adds_goes_to_the_tray(tmp_path):
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    drain(ws, StandIn(2))
    notes = all_words(ws)
    # An older Orbital cuts INDEX from the end and appends to the old files.
    index = get(ws, "INDEX.md")
    put(ws, "INDEX.md", index[: index.index("topics/") + 10])
    put(ws, "LESSONS.md", get(ws, "LESSONS.md") + "\n## New\n- Learned by the old version\n"
                          "  <!--mem id:zz created:2026-12-25 touched:2026-12-25-->\n  - with a detail\n")
    put(ws, "DECISIONS.md", "# DECISIONS\n\n- Chosen in an open chat\n")
    topic_move.settle(ws)
    tray = topics.read_page(ws, topics.TRAY)
    assert {"Learned by the old version - with a detail", "Chosen in an open chat"} <= {
        topics.words(b) for b in tray.notes}
    assert topic_move.old_notes(ws, "LESSONS.md") == topic_move.old_notes(ws, "DECISIONS.md") == []
    assert_nothing_lost(ws, notes)
    for name in topics.topic_names(ws):
        assert f"orbital/topics/{name}.md" in get(ws, "INDEX.md")


def test_going_back_to_an_older_version_that_puts_the_old_files_back(tmp_path):
    """Someone copies the backup over the new files: the notes that are on
    pages already are recognised by their words and not doubled."""
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    backup = topics.read_state(ws)["backup"]
    drain(ws, StandIn(2))
    put(ws, "LESSONS.md", get(ws, f"{backup}/LESSONS.md"))
    topic_move.settle(ws)
    seen = [topics.words(b) for n in (*topics.topic_names(ws), topics.TRAY) for b in topics.read_page(ws, n).notes]
    assert len(seen) == len(set(seen))


# --- splitting a note --------------------------------------------------------

def block(text):
    return state_blocks.parse(text)[1][0]


def test_a_note_is_cut_only_where_its_own_words_are():
    b = block("- Look at the CPU first. Agents are checked every 75 s.\n  <!--mem id:a-->\n  - a detail\n  - another")
    assert topic_tidy.cut(b, ["Look at the CPU first.", "Agents are checked every 75 s. - a detail - another"]) == [
        ["- Look at the CPU first."],
        ["- Agents are checked every 75 s.", "  - a detail", "  - another"]]
    # the markers of the detail lines left out, the rest the same
    assert topic_tidy.cut(b, ["Look at the CPU first. Agents are checked every 75 s.", "a detail another"]) == [
        ["- Look at the CPU first. Agents are checked every 75 s."], ["- a detail", "  - another"]]
    for wrong in (["Look at the CPU.", "Agents are checked every 75 s. - a detail - another"],
                  ["Agents are checked every 75 s. - a detail - another", "Look at the CPU first."],
                  ["Look at the CPU first. Agents are checked every 75 s. - a detail - another"],
                  [None, 3]):
        assert topic_tidy.cut(b, wrong) is None


# --- the tray ---------------------------------------------------------------

def started(ws):
    os.makedirs(os.path.join(ws, ORBITAL, "topics"), exist_ok=True)
    topics.update_state(ws, format=1, adopted="2026-12-26")
    return ws


def tray(ws, n, start=0):
    return topics.add_notes(ws, topics.TRAY, [topics.make_note(f"Note number {i}") for i in range(start, start + n)])


def answer(text):
    async def ask(_prompt):
        return text if isinstance(text, str) else json.dumps(text)
    return ask


def run(ws, reply):
    job = topic_tidy.next_job(ws)
    return job.key, asyncio.run(topic_tidy.run_job(ws, job, answer(reply)))


def test_the_tray_is_sorted_at_ten_new_notes_and_what_stays_does_not_start_it_again(tmp_path):
    ws = started(str(tmp_path))
    ids = tray(ws, 9)
    assert topic_tidy.next_job(ws) is None
    ids += tray(ws, 1, 9)
    new = [{"name": "Releasing!", "title": "Releasing", "when": "Before a release"},
           {"name": "lonely", "title": "Lonely", "when": "Before two things"}]
    ok = run(ws, {"new_topics": new, "notes": {
        **{i: {"topic": "Releasing!"} for i in ids[:3]}, **{i: {"topic": "lonely"} for i in ids[3:5]}}})
    assert ok == ("tray", True)
    assert topics.topic_names(ws) == ["releasing"]           # two notes do not make a topic
    assert {b.id for b in topics.read_page(ws, "releasing").notes} == set(ids[:3])
    assert {b.id for b in topics.read_page(ws, topics.TRAY).notes} == set(ids[3:])
    assert topic_tidy.next_job(ws) is None
    tray(ws, 9, 100)
    assert topic_tidy.next_job(ws) is None
    tray(ws, 1, 200)
    assert topic_tidy.next_job(ws).key == "tray"


# --- pages ------------------------------------------------------------------

def big_page(ws, n=20, name="big"):
    return topics.add_notes(ws, name, [topics.make_note(f"Fact {name} {i} " + "word " * 220) for i in range(n)],
                            title="Big", when="Before big things")


def test_two_records_land_while_a_split_is_applied(tmp_path, monkeypatch):
    """One while the model thinks, one between reading a page and writing it."""
    from agent_os.agent import memory_editor, record_reply
    ws = started(str(tmp_path))
    ids = big_page(ws)
    topic_tidy._mark_compared(ws, ids)
    before = all_words(ws)
    job = topic_tidy.next_job(ws)
    assert job.key == "split:big"

    def record(text):
        rec = record_reply.parse(ws, f"<orbit-record>\n<add path=\"orbital/topics/big.md\">\n- {text}\n</add>\n</orbit-record>")
        record_reply.apply(ws, rec, session_id="s", agent="codex")

    real, late = topics._replace, []

    def replace(path, seen, text, attrib=None):
        if path.endswith("big.md") and not late:
            late.append(1)                        # an agent's own tool, no lock
            with open(path, "ab") as f:
                f.write(b"- Written by hand in between\n")
        return real(path, seen, text, attrib)

    async def go():
        async def ask(_prompt):
            async with memory_editor.record_lock(ws):
                record("Learned while the model was thinking")
            return json.dumps({"stays": {"title": "One", "when": "Before one"},
                               "new": {"name": "two", "title": "Two", "when": "Before two"},
                               "move": ids[:10] + ["made-up"]})
        monkeypatch.setattr(topics, "_replace", replace)
        waiting = asyncio.create_task(topic_tidy.run_job(ws, job, ask))
        ok = await waiting
        async with memory_editor.record_lock(ws):
            record("Learned right after")
        return ok
    assert asyncio.run(go())
    assert late
    now = all_words(ws)
    assert before <= now
    one, two = topics.read_page(ws, "big"), topics.read_page(ws, "two")
    assert {b.id for b in two.notes} == set(ids[:10])
    said = {topics.words(b) for b in one.notes}
    assert {"Learned while the model was thinking", "Written by hand in between", "Learned right after"} <= said
    assert (one.title, one.when, two.title) == ("One", "Before one", "Two")
    assert "orbital/topics/two.md" in get(ws, "INDEX.md")


def test_two_records_waiting_for_the_lock_while_a_split_is_applied(tmp_path):
    from agent_os.agent import memory_editor
    ws = started(str(tmp_path))
    ids = big_page(ws)
    topic_tidy._mark_compared(ws, ids)
    job = topic_tidy.next_job(ws)

    async def go():
        async def record(n):
            async with memory_editor.record_lock(ws):
                await asyncio.to_thread(topics.add_notes, ws, "big", [topics.make_note(f"Record {n}")])
        tasks = [asyncio.create_task(topic_tidy.run_job(ws, job, answer(
            {"stays": {"title": "One", "when": "x"}, "new": {"name": "two", "title": "Two", "when": "y"},
             "move": ids[:10]}))), *(asyncio.create_task(record(n)) for n in (1, 2))]
        return await asyncio.gather(*tasks)
    assert asyncio.run(go())[0]
    assert {"Record 1", "Record 2"} <= all_words(ws)
    assert len(topics.read_page(ws, "big").notes) + len(topics.read_page(ws, "two").notes) == 22


def test_a_change_that_would_lose_a_note_is_undone(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    ids = big_page(ws)
    topic_tidy._mark_compared(ws, ids)
    job = topic_tidy.next_job(ws)
    was = {n: get(ws, f"topics/{n}") for n in os.listdir(os.path.join(ws, ORBITAL, "topics"))}
    monkeypatch.setattr(topics, "add_notes", lambda *a, **k: [])       # the bug
    assert asyncio.run(topic_tidy.run_job(ws, job, answer(
        {"stays": {"title": "One", "when": "x"}, "new": {"name": "two", "title": "Two", "when": "y"},
         "move": ids[:10]}))) is False
    assert {n: get(ws, f"topics/{n}") for n in os.listdir(os.path.join(ws, ORBITAL, "topics"))} == was


def test_comparing_retires_a_replaced_note_and_keeps_its_warning(tmp_path):
    ws = started(str(tmp_path))
    ids = topics.add_notes(ws, "ci", [
        topics.make_note("The runner is macos-14", before="changing the CI runner"),
        topics.make_note("The runner is macos-15"), topics.make_note("Builds take 20 min"),
        topics.make_note("Builds take 40 min"), topics.make_note("Same as another")],
        title="CI", when="Before CI work")
    ok = run(ws, {"replaced": [{"id": ids[0], "by": ids[1]}, {"id": ids[1], "by": ids[0]}],
                  "repeated": [{"id": ids[4], "same_as": "nope"}], "disagree": [[ids[2], ids[3]]],
                  "when": "Before changing CI"})
    assert ok == ("compare:ci", True)
    page = {b.id: b for b in topics.read_page(ws, "ci").notes}
    assert set(page) == set(ids[1:])
    assert page[ids[1]].fields["before"] == "changing the CI runner"
    assert page[ids[2]].fields["disagrees"] == ids[3] and page[ids[3]].fields["disagrees"] == ids[2]
    gone = topics.read_history(ws, "ci").notes
    assert [(b.id, b.fields["replaced_by"]) for b in gone] == [(ids[0], ids[1])]
    assert "Before changing CI. **Warnings before:** changing the CI runner" in get(ws, "INDEX.md")
    assert topic_tidy.next_job(ws) is None


# --- the index --------------------------------------------------------------

def test_a_long_index_is_shortened_in_three_steps_and_warnings_stay_visible(tmp_path):
    ws = started(str(tmp_path))
    put(ws, "INDEX.md", "# INDEX\n\n- `web/ci.yml` — the pipeline\n")
    for i in range(90):
        topics.add_notes(ws, f"t{i:02}", [topics.make_note(f"Fact {i}", before="danger 7" if i == 7 else "")],
                         title=f"Topic {i}", when=f"Before thing {i}", today=f"2026-01-{1 + i % 28:02}")
    topics.reconcile(ws)
    notes = all_words(ws)
    assert topic_tidy.index_size(ws)[0] > 80
    jobs = [k for k, ok in drain(ws, StandIn(1)) if ok]
    assert jobs[:3] == ["index:files", "index:join", "index:group"]
    assert_nothing_lost(ws, notes)
    assert topic_tidy.index_size(ws)[0] <= 80
    index = get(ws, "INDEX.md")
    assert "danger 7" in index and "web/ci.yml" not in index
    assert "`web/ci.yml` — the pipeline" in all_words(ws)
    listed = index + "".join(get(ws, f"topics/{n}") for n in os.listdir(os.path.join(ws, ORBITAL, "topics"))
                             if n.startswith("_group-"))
    assert all(f"{n}.md" in listed for n in topics.topic_names(ws))


# --- failures ----------------------------------------------------------------

def test_a_useless_answer_changes_nothing_waits_and_is_given_up(tmp_path):
    ws = started(str(tmp_path))
    tray(ws, 10)
    was = get(ws, "topics/_tray.md")
    for n in range(topic_tidy.GIVE_UP_AFTER):
        assert run(ws, "I am out of quota.") == ("tray", False)
        assert topic_tidy.paused(ws)
    assert get(ws, "topics/_tray.md") == was
    assert topic_tidy.next_job(ws) is None
    tray(ws, 1, 50)                                   # something new: tried afresh
    assert run(ws, {"notes": {}, "new_topics": []})[1]
    assert not topic_tidy.paused(ws)


def test_old_notes_do_not_flood_the_tray_when_no_topics_can_be_drafted(tmp_path):
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    for _ in range(topic_tidy.GIVE_UP_AFTER):
        run(ws, "no")
    assert topic_tidy.next_job(ws) is None
    assert topics.read_page(ws, topics.TRAY).notes == []


def test_a_very_large_project_waits_for_a_yes(tmp_path, monkeypatch):
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    monkeypatch.setattr(topic_tidy, "ASK_FIRST_TOKENS", 10)
    assert topic_tidy.ask_first(ws) and topic_tidy.next_job(ws) is None
    topics.update_state(ws, sort_ok=False)
    assert not topic_tidy.ask_first(ws) and topic_tidy.next_job(ws) is None
    topics.update_state(ws, sort_ok=True)
    assert topic_tidy.next_job(ws).key == "plan"
