"""Keeping topics in shape and moving an old project's notes to them
(agent_os/agent/topic_tidy.py, topic_move.py). The model is a stand-in."""
import asyncio
import json
import os
import random
from types import SimpleNamespace

import pytest

from agent_os.agent import memory_entries, state_blocks, topic_move, topic_tidy, topics
from tests.unit.topic_standin import StandIn, compared, inventory, restart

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
    return {w for _id, w in inventory(ws)}


def topic_text(ws, name):
    """What all files of a topic say."""
    folder = topics.topic_dir(ws, name)
    return "".join(get(ws, f"topics/{name}/{n}") for n in sorted(os.listdir(folder)))


def tree(ws):
    """Every memory file and its bytes, the backups and Orbital's bookkeeping left out."""
    out = {}
    for base, _dirs, names in os.walk(os.path.join(ws, ORBITAL)):
        if "backups" not in base:
            out.update({os.path.join(base, n): topics._read_bytes(os.path.join(base, n)) for n in names if n.endswith(".md")})
    return out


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
def test_every_old_note_ends_up_in_a_topic_word_for_word(tmp_path, seed, lines):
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
    assert "odd:x" in "".join(topic_text(ws, n) for n in topics.topic_names(ws))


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


REST = ("- Second\n  <!--mem id:s2 created:2026-03-02-->\n  - its detail\n\n- Third, no id\n\n## Tests\n"
        "- Fourth\n  <!--mem id:s4 created:2026-03-04-->\n")


@pytest.mark.parametrize("mark", ["```", "~~~", "````"])
@pytest.mark.parametrize("name,code,own", [
    ("a comment", "  {m}sh\n  rm -rf x\n  # then install\n  npm ci\n  {m}\n", True),
    ("a blank line", "  {m}sh\n  rm -rf x\n\n  npm ci\n  {m}\n", True),
    ("both, more than once", "  {m}\n\n  # a\n\n  # b\n  c\n\n  {m}\n  after it\n", True),
    ("a list inside", "  {m}yaml\n  steps:\n\n  - run: npm ci\n  {m}\n", True),
    ("on a detail line", "  - {m}sh\n    a\n\n    b\n    {m}\n", True),
    ("two blocks", "  {m}\n  # a\n  {m}\n  and\n  {m}\n\n  b\n  {m}\n", True),
    ("after a blank line", "\n  {m}sh\n  a\n\n  # b\n  {m}\n", True),
    ("at the margin", "\n{m}sh\nrm -rf x\n# then install\n\nnpm ci\n- run: x\n{m}\n\n", True),
    ("text after a margin block", "{m}\na\n{m}\n\n", True),
    ("the closing mark not indented", "  {m}sh\n  a\n  # b\n{m}\n", True),
    ("never closed", "  {m}sh\n  a\n  # b\n\n  c\n", True),
    ("never closed at the margin", "\n{m}sh\na\n# b\n\n", True),
    ("never closed, right before a note", "{m}\n", True),
    ("one stray mark", "  {m} \n", True),
    ("marks on one line", "  {m}npm ci{m}\n  # b\n", True),
])
@pytest.mark.parametrize("later", ["", "- Fifth\n  {m}sh\n  x\n  {m}\n", "- Fifth\n\n{m}sh\nx\n\ny\n{m}\n",
                                   "- Fifth\n  {m}\n\n- Sixth\n  # x\n  {m}\n"])
def test_code_in_a_note_never_takes_the_notes_after_it(tmp_path, mark, name, code, own, later):
    ws = str(tmp_path)
    text = "# LESSONS\n\n## Build\n- Rebuild from cold.\n  <!--mem id:first created:2026-03-01-->\n" + \
        code.replace("{m}", mark) + REST + later.replace("{m}", mark)
    put(ws, "LESSONS.md", text)
    assert topic_move.adopt(ws)
    topic_move.check_same_text(text, get(ws, "LESSONS.md"))
    notes = topic_move.old_notes(ws, "LESSONS.md")
    said = {topics.words(b): b for b in notes}
    assert "Second - its detail" in said and "Third, no id" in said and "Fourth" in said
    assert said["Second - its detail"].id == "s2" and said["Fourth"].id == "s4"
    first = next(b for b in notes if b.id == "first")
    assert not any(w in topics.words(first) for w in ("Second", "Third", "Fourth", "Fifth"))
    if "never" not in name and "marks on" not in name and "stray" not in name:
        want = [ln.strip() for ln in code.replace("{m}", mark).split("\n") if ln.strip()]
        assert [ln.strip() for ln in first.content_lines[1:]] == want     # its code came along whole
    drain(ws, StandIn(1))
    assert_nothing_lost(ws, said)


def test_the_hidden_line_under_a_code_block_stays_with_its_note(tmp_path):
    ws = str(tmp_path)
    put(ws, "LESSONS.md", "- One\n  ```\n  a\n\n  b\n  ```\n  <!--mem id:one created:2026-03-01-->\n- Two\n")
    topic_move.adopt(ws)
    assert [(b.id, b.text) for b in topic_move.old_notes(ws, "LESSONS.md")] == [("one", "One ``` a b ```"), ("two", "Two")]


def test_a_note_with_a_blank_line_in_its_code_moves_whole_and_unchanged(tmp_path):
    """Written by hand or with an agent's own tools."""
    ws = started(str(tmp_path))
    code = "  ```sh\n  a\n\n  # then\n  b\n  ```\n"
    put(ws, "topics/_tray.md", "- Do it cold\n  <!--mem id:cold-->\n" + code + "- Next\n  <!--mem id:next-->\n")
    topics.add_notes(ws, "build", [topics.make_note("x")], title="Build", when="Before a build")
    b = topics.read_page(ws, topics.TRAY).notes[0]
    topics.add_notes(ws, "build", [b.lines])
    topics.drop_notes(ws, topics.TRAY, [b])
    assert code in get(ws, "topics/build/cold.md") and {n.id for n in topics.read_page(ws, "build").notes} == {"cold", "x"}
    assert "then" not in get(ws, "topics/_tray.md") and "- Next" in get(ws, "topics/_tray.md")


# --- old notes that need not be read again ------------------------------------------

def old_batch(ws):
    put(ws, "DECISIONS.md", "# DECISIONS\n\n- We ship on Tuesday\n  <!--mem id:dec created:2026-01-01-->\n")
    put(ws, "LESSONS.md", "# LESSONS\n\n" + "".join(
        f"- {text}\n  <!--mem id:{i} created:2026-01-01{more}-->\n{detail}" for i, text, more, detail in (
            ("empty", "The release", "", ""), ("detail", "The build", "", "  - fails when cold\n"),
            ("kept", "Sign after copying", "", ""), ("again", "Copy, then sign", "", ""),
            ("past", "Branch x is green", "", ""), ("astray", "Batch 7 went out", "", ""),
            ("warn", "Never run it twice", "", ""), ("mine", "Ask me first", " kind:rule", ""),
            ("chose", "Chosen: sqlite", "", ""), ("a", "Same as b", "", ""), ("b", "Same as a", "", ""),
            ("gone", "Same as past", "", ""), ("self", "Same as itself", "", ""), ("odd", "Odd reason", "", ""))))
    assert topic_move.adopt(ws)
    run(ws, {"topics": [{"name": "t1", "title": "T1", "when": "Before t1"}, {"name": "t2", "title": "T2", "when": "Before t2"}]})


def test_the_clean_up_sends_three_kinds_to_history_and_nothing_else(tmp_path):
    ws = str(tmp_path)
    old_batch(ws)
    before = inventory(ws)
    assert "leave_out" in topic_tidy.next_job(ws).prompt
    out = {"topic": "t1", "kind": "lesson", "leave_out": "passing"}
    assert run(ws, {"notes": {"dec": {**out, "kind": "lesson"}}})[1]          # its file says it is a decision
    rep = {"topic": "t1", "kind": "lesson", "leave_out": "repeat"}
    assert run(ws, {"notes": {
        "empty": {"topic": "t1", "leave_out": "empty"}, "detail": {"topic": "t1", "leave_out": "empty"},
        "kept": {"topic": "t2"}, "again": {**rep, "same_as": "kept"},
        "past": {**out, "topic": "t2"}, "astray": {**out, "topic": "tray"},
        "warn": {**out, "before": "running it"}, "mine": out, "chose": {**out, "kind": "decision"},
        "a": {**rep, "same_as": "b"}, "b": {**rep, "same_as": "a"}, "gone": {**rep, "same_as": "past"},
        "self": {**rep, "same_as": "self"}, "odd": {**out, "leave_out": ["old"]}}}) == ("old:LESSONS.md", True)
    ids = {n: {b.id for b in topics.read_history(ws, n).notes} for n in ("t1", "t2", topic_move.UNSORTED_HISTORY)}
    assert ids == {"t1": {"empty", "again"}, "t2": {"past"}, topic_move.UNSORTED_HISTORY: {"astray"}}
    assert {b.id for b in topics.read_page(ws, "t1").notes} == {
        "dec", "detail", "warn", "mine", "chose", "a", "b", "gone", "self", "odd"}
    assert {b.id for b in topics.read_page(ws, "t2").notes} == {"kept"}
    assert topics.read_page(ws, topics.TRAY).notes == [] and topic_move.pending(ws) == {}
    assert inventory(ws) == before
    again = next(b for b in topics.read_history(ws, "t1").notes if b.id == "again")
    assert again.fields["replaced_by"] == "kept" and again.fields["retired"]
    assert topic_move.MOVED_LINE in get(ws, "LESSONS.md") and "`orbital/topics/`" in topic_move.MOVED_LINE
    assert "history/t1.md" in get(ws, "topics/t1/_list.md")


def test_a_repeat_of_a_note_that_was_not_filed_stays(tmp_path):
    ws = str(tmp_path)
    old_batch(ws)
    run(ws, {"notes": {"dec": {"topic": "t1"}}})
    run(ws, {"notes": {"again": {"topic": "t1", "leave_out": "repeat", "same_as": "kept"}, "kept": {"topic": "nowhere"}}})
    assert {b.id for b in topics.read_page(ws, "t1").notes} == {"dec", "again"}


def test_a_stop_after_history_was_written_leaves_one_copy(tmp_path):
    """Also when the topic itself has no note yet."""
    ws = str(tmp_path)
    old_batch(ws)
    run(ws, {"notes": {"dec": {"topic": "t1"}}})
    before = inventory(ws)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(topic_move, "remove_old", lambda *a, **k: (_ for _ in ()).throw(Killed()))
        m.setattr(topic_tidy, "_put_back", lambda *a: None)
        with pytest.raises(Killed):
            run(ws, {"notes": {"past": {"topic": "t2", "leave_out": "passing"}, "kept": {"topic": "t1"}}})
    assert "t2" not in topics.topic_names(ws) and inventory(ws) != before
    topic_move.settle(ws)
    assert inventory(ws) == before
    assert not {"past", "kept"} & set(topic_move.pending(ws)["LESSONS.md"])


def test_the_backup_holds_topics_when_only_the_bookkeeping_was_lost(tmp_path):
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    drain(ws, StandIn(1))
    was, words_ = {os.path.relpath(p, os.path.join(ws, ORBITAL)): raw for p, raw in tree(ws).items()}, all_words(ws)
    os.remove(os.path.join(ws, ORBITAL, topics.STATE_FILENAME))
    assert topic_move.adopt(ws)
    backup = topics.read_state(ws)["backup"]
    for rel, raw in was.items():
        assert topics._read_bytes(os.path.join(ws, ORBITAL, backup, rel)) == raw, rel
    assert all_words(ws) == words_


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
    monkeypatch.setattr(topics, "_write_bytes", step(topics._write_bytes))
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
        restart(ws)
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


def test_stopped_at_every_step_of_dividing_and_joining(tmp_path, monkeypatch):
    monkeypatch.setattr(topic_tidy, "LIST_TOKENS", 260)
    monkeypatch.setattr(topics, "INDEX_LINES", 5)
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
        restart(ws)
        topic_move.start(ws)
        assert want <= all_words(ws)
        seen = [topics.words(b) for name in (*topics.topic_names(ws), topics.TRAY)
                for b in topics.read_page(ws, name).notes]
        assert len(seen) == len(set(seen))
        if count[0] <= n:
            break
    assert stops > 15 and {"tray", "divide", "index:join"} <= kinds


# --- headings of the old files -------------------------------------------------

HEADED = ("# LESSONS\n\n## Investigate existing evidence before duplicating work, always\n- Search first\n"
          "  <!--mem id:one created:2026-01-01-->\n\n## Layout, project context page and coordination (2026-11-29)\n\n"
          "### Deeper\n1. Two boxes\n   <!--mem id:two created:2026-01-01-->\n\n### Never tag on a Friday\n\n"
          "## Short and empty\n\n## Last\n- Third\n  <!--mem id:three created:2026-01-01-->\n")


def test_a_heading_whose_notes_were_sorted_away_is_no_note(tmp_path):
    ws = str(tmp_path)
    lessons(ws, HEADED, "t1")
    whole = next(b.id for b in topic_move.old_notes(ws, "LESSONS.md") if b.text == "Never tag on a Friday")
    assert run(ws, {"notes": {eid: {"topic": "t1"} for eid in ("one", "two", whole)}})[1]
    for _ in range(3):                                # every look at the files brings them in order
        topic_move.settle(ws)
        assert topics.read_page(ws, topics.TRAY).notes == []
    assert "## Investigate existing" in get(ws, "LESSONS.md")
    assert topic_move.pending(ws) == {"LESSONS.md": ["three"]}
    run(ws, {"notes": {"three": {"topic": "t1"}}})
    topic_move.settle(ws)
    assert all_words(ws) == {"Search first", "Two boxes", "Never tag on a Friday", "Third"}
    assert topic_move.MOVED_LINE in get(ws, "LESSONS.md") and "sections" not in topics.read_state(ws)


def test_headings_an_open_chat_adds_later_are_told_apart_too(tmp_path):
    ws = str(tmp_path)
    lessons(ws, HEADED, "t1")
    put(ws, "LESSONS.md", get(ws, "LESSONS.md") + "\n### New section\n- New note\n\n### A new entry that is only a heading\n")
    for _ in range(3):
        topic_move.settle(ws)
    assert {b.text for b in topics.read_page(ws, topics.TRAY).notes} == {"New note", "A new entry that is only a heading"}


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
        assert f"orbital/topics/{name}/_list.md" in get(ws, "INDEX.md")


@pytest.mark.parametrize("under", ["", "  - put under it by an agent\n"])
def test_our_own_line_never_becomes_a_note(tmp_path, under):
    """An older Orbital turns the line that says where the notes went into a
    note, with an id and all."""
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    drain(ws, StandIn(2))
    for f in (*topic_move.LIVE, "LESSONS_ARCHIVE.md"):
        put(ws, f, f"<!--format old header-->\n# {f}\n\n- {topic_move.MOVED_LINE}\n"
                   f"  <!--mem id:the-notes-{f[0].lower()} created:2026-12-26 touched:2026-12-26-->\n{under}\n"
                   f"## Newer\n- Written by the old one in {f}\n  <!--mem id:old-{f[0]} created:2026-12-26-->\n")
    topic_move.settle(ws)
    now = all_words(ws)
    assert not any("notes of this file are" in w for w in now)
    assert "Written by the old one in LESSONS.md" in now
    assert ("put under it by an agent" in now) is bool(under)
    assert "notes of this file are" not in get(ws, "INDEX.md")
    assert get(ws, "LESSONS.md").count(topic_move.MOVED_LINE) == 1
    was = get(ws, "LESSONS.md")
    topic_move.settle(ws)
    assert get(ws, "LESSONS.md") == was


def test_text_typed_into_an_old_file_does_not_leave_with_its_last_note(tmp_path):
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    topics.add_notes(ws, topics.TRAY, [b.lines for b in topic_move.old_notes(ws, "LESSONS.md")])
    put(ws, "LESSONS.md", get(ws, "LESSONS.md") + "\nTyped just now, on its own.\n")
    topic_move.remove_old(ws, "LESSONS.md", [b for b in topic_move.old_notes(ws, "LESSONS.md") if b.id])
    assert "Typed just now, on its own." in get(ws, "LESSONS.md")
    topic_move.settle(ws)
    assert "Typed just now, on its own." in all_words(ws)
    assert get(ws, "LESSONS.md").count(topic_move.MOVED_LINE) == 1


def test_going_back_to_an_older_version_that_puts_the_old_files_back(tmp_path):
    """Someone copies the backup over the new files: the notes that are in
    topics already are recognised by their words and not doubled."""
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    backup = topics.read_state(ws)["backup"]
    drain(ws, StandIn(2))
    put(ws, "LESSONS.md", get(ws, f"{backup}/LESSONS.md"))
    topic_move.settle(ws)
    seen = [topics.words(b) for n in (*topics.topic_names(ws), topics.TRAY) for b in topics.read_page(ws, n).notes]
    assert len(seen) == len(set(seen))


TWINS = ("# LESSONS\n\n- Never erase backups\n  <!--mem id:old created:2026-01-01-->\n"
         "- Never erase backups\n  <!--mem id:protect created:2026-01-02{more}-->\n")


def lessons(ws, text, *topic_names):
    """A project just changed to topics, its notes planned into ``topic_names``."""
    put(ws, "LESSONS.md", text)
    assert topic_move.adopt(ws)
    run(ws, {"topics": [{"name": n, "title": n.upper(), "when": f"Before {n}"} for n in topic_names]})


@pytest.mark.parametrize("more", [" kind:rule", ""])
def test_an_old_note_does_not_leave_because_history_says_the_same(tmp_path, more):
    ws = str(tmp_path)
    lessons(ws, TWINS.replace("{more}", more), "t1")
    assert run(ws, {"notes": {"old": {"topic": "tray", "leave_out": "passing"}, "protect": {"topic": "nowhere"}}})[1]
    assert topic_move.pending(ws) == {"LESSONS.md": ["protect"]}
    topic_move.settle(ws)
    assert [b.id for b in topic_move.old_notes(ws, "LESSONS.md")] == ["protect"]
    assert run(ws, {"notes": {"protect": {"topic": "t1"}}})[1]
    b, = topics.read_page(ws, "t1").notes
    assert (b.id, b.fields["kind"]) == ("protect", "rule" if more else "lesson") and topic_move.pending(ws) == {}


def test_a_new_line_in_an_old_file_that_history_says_too_goes_to_the_tray(tmp_path):
    ws = str(tmp_path)
    lessons(ws, "- Never erase backups\n  <!--mem id:old created:2026-01-01-->\n", "t1")
    run(ws, {"notes": {"old": {"topic": "t1", "leave_out": "passing"}}})
    put(ws, "LESSONS.md", "- Never erase backups\n")
    topic_move.settle(ws)
    assert [b.text for b in topics.read_page(ws, topics.TRAY).notes] == ["Never erase backups"]


def test_a_rule_does_not_leave_an_old_file_for_a_plain_note_that_says_the_same(tmp_path):
    ws = str(tmp_path)
    lessons(ws, TWINS.replace("{more}", " kind:rule"), "t1")
    run(ws, {"notes": {"old": {"topic": "t1"}, "protect": {"topic": "nowhere"}}})
    assert topic_move.pending(ws) == {"LESSONS.md": ["protect"]}
    run(ws, {"notes": {"protect": {"topic": "t1"}}})
    assert {b.id: b.fields["kind"] for b in topics.read_page(ws, "t1").notes} == {"old": "lesson", "protect": "rule"}


def test_a_change_that_leaves_an_old_note_in_history_only_as_another_is_undone(tmp_path):
    ws = str(tmp_path)
    lessons(ws, TWINS.replace("{more}", ""), "t1")
    was = tree(ws)
    old, protect = topic_move.old_notes(ws, "LESSONS.md")
    with pytest.raises(topic_move.MoveFailed, match="only another"), topic_tidy.guarded(ws):
        topics.add_history(ws, "t1", [old.lines])
        topic_move.remove_old(ws, "LESSONS.md", [old, protect])
    assert tree(ws) == was


# --- a note that changed after the question ----------------------------------

@pytest.mark.parametrize("edit", [("alpha beta", "Never erase backups"), ("created:2026-01-01", "created:2026-01-01 kind:rule")])
def test_an_old_note_changed_after_the_question_waits(tmp_path, edit):
    ws = str(tmp_path)
    lessons(ws, "- alpha beta\n  <!--mem id:a created:2026-01-01-->\n- Other\n  <!--mem id:b created:2026-01-02-->\n", "t1")
    job = topic_tidy.next_job(ws)
    put(ws, "LESSONS.md", get(ws, "LESSONS.md").replace(*edit))
    assert asyncio.run(topic_tidy.run_job(ws, job, answer({"notes": {
        "a": {"topic": "t1", "leave_out": "passing"}, "b": {"topic": "t1", "leave_out": "repeat", "same_as": "a"}}})))
    assert topic_move.pending(ws) == {"LESSONS.md": ["a"]} and edit[1] in get(ws, "LESSONS.md")
    assert [b.id for b in topics.read_page(ws, "t1").notes] == ["b"] and not topics.read_history(ws, "t1").notes


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("edit", [("Fact ", "No longer fact "), ("<!--mem ", "<!--mem before:tagging ")])
def test_a_pair_with_a_note_changed_after_the_question_is_not_applied(tmp_path, side, edit):
    ws = started(str(tmp_path))
    ids = topics.add_notes(ws, "ci", [topics.make_note(f"Fact {i}") for i in range(10)], title="CI", when="Before CI")
    job = topic_tidy.next_job(ws)
    rel = f"topics/ci/{ids[side]}.md"
    put(ws, rel, get(ws, rel).replace(*edit))
    assert asyncio.run(topic_tidy.run_job(ws, job, answer({
        "replaced": [{"id": ids[0], "by": ids[1]}, {"id": ids[2], "by": ids[3]}], "disagree": [[ids[side], ids[4]]]})))
    assert [b.id for b in topics.read_history(ws, "ci").notes] == [ids[2]]
    assert not any(b.fields.get("disagrees") for b in topics.read_page(ws, "ci").notes)
    assert topic_tidy.next_job(ws).key == "compare:ci" and f"[{ids[side]}]" in topic_tidy.next_job(ws).prompt.split("New notes:")[1]


def test_a_tray_note_changed_after_the_question_stays_there(tmp_path):
    ws = started(str(tmp_path))
    ids = tray(ws, 10)
    topics.add_notes(ws, "t1", [topics.make_note("x")], title="T1", when="Before t1")
    job = topic_tidy.next_job(ws)
    put(ws, "topics/_tray.md", get(ws, "topics/_tray.md").replace("- Note number 3\n", "- Never do number 3\n"))
    assert asyncio.run(topic_tidy.run_job(ws, job, answer({"notes": {i: {"topic": "t1"} for i in ids}})))
    assert [b.text for b in topics.read_page(ws, topics.TRAY).notes] == ["Never do number 3"]
    assert ids[3] not in topics.read_state(ws)["tray_seen"]


def test_a_note_changed_after_the_question_is_not_divided_off(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    ids = big_topic(ws, monkeypatch)
    job = topic_tidy.next_job(ws)
    rel = f"topics/big/{ids[0]}.md"
    put(ws, rel, get(ws, rel).replace("Fact big 0", "Something else"))
    assert asyncio.run(topic_tidy.run_job(ws, job, answer(divided(ids[:10]))))
    assert in_part(ws, "big", "two") == set(ids[1:10])


def test_a_note_made_a_rule_while_it_moves_is_not_dropped(tmp_path):
    ws = str(tmp_path)
    one = two_topics(ws)
    with pytest.raises(topic_move.MoveFailed, match="edited|twice"), topic_tidy.guarded(ws):
        topics.add_notes(ws, "b", [one.lines])
        put(ws, "topics/a/one.md", get(ws, "topics/a/one.md").replace("odd:x", "odd:x kind:rule"))
        topics.drop_notes(ws, "a", [one])
    assert [b.fields.get("kind") for b in topics.read_page(ws, "a").notes] == ["rule"]
    assert "one" not in {b.id for b in topics.read_page(ws, "b").notes}


# --- labels, pieces and repeats of filed notes --------------------------------

def test_pieces_keep_the_warning_unless_the_answer_gives_one_its_own(tmp_path):
    ws = str(tmp_path)
    lessons(ws, "- alpha beta gamma\n  <!--mem id:abc created:2026-01-01 before:deploy-->\n", "t1")
    assert run(ws, {"notes": {"abc": {"parts": [
        {"text": "alpha", "topic": "t1"}, {"text": "beta", "topic": "t1", "before": " "},
        {"text": "gamma", "topic": "t1", "before": "tagging"}]}}})[1]
    assert {b.text: b.fields.get("before") for b in topics.read_page(ws, "t1").notes} == {
        "alpha": "deploy", "beta": "deploy", "gamma": "tagging"}


def test_a_note_of_the_decisions_file_stays_a_decision(tmp_path):
    ws = str(tmp_path)
    put(ws, "DECISIONS.md", "- We ship on Tuesday\n  <!--mem id:dec created:2026-01-01-->\n"
                            "- One. Two.\n  <!--mem id:cut created:2026-01-01-->\n")
    lessons(ws, "", "t1")
    assert run(ws, {"notes": {"dec": {"topic": "t1", "kind": "fact", "leave_out": "passing"}, "cut": {"parts": [
        {"text": "One.", "topic": "t1", "kind": "fact"}, {"text": "Two.", "topic": "t1", "kind": "lesson"}]}}})[1]
    assert [b.fields["kind"] for b in topics.read_page(ws, "t1").notes] == ["decision"] * 3


@pytest.mark.parametrize("parts", [("alpha", "beta gamma"), ("alpha beta", "gamma")])
def test_a_split_that_was_stopped_is_finished(tmp_path, parts):
    """Also when the next answer cuts the note elsewhere."""
    ws = str(tmp_path)
    lessons(ws, "- alpha beta gamma\n  <!--mem id:abc created:2026-01-01-->\n", "t1")
    topics.add_notes(ws, topics.TRAY, [topics.make_note("alpha", id="alpha", split_from="abc")])      # the stop
    topic_move.settle(ws)
    assert topic_move.pending(ws) == {"LESSONS.md": ["abc"]}
    assert run(ws, {"notes": {"abc": {"parts": [{"text": p, "topic": "t1"} for p in parts]}}}) == ("old:LESSONS.md", True)
    assert topic_move.pending(ws) == {}
    said = [b.text for n in ("t1", topics.TRAY) for b in topics.read_page(ws, n).notes]
    assert sorted(said) == sorted({"alpha", *parts})


def test_a_repeat_of_a_note_that_was_cut_stays(tmp_path):
    ws = str(tmp_path)
    lessons(ws, "- alpha beta\n  <!--mem id:ab created:2026-01-01-->\n- Same as alpha\n  <!--mem id:again created:2026-01-01-->\n", "t1")
    run(ws, {"notes": {"ab": {"parts": [{"text": "alpha", "topic": "t1"}, {"text": "beta", "topic": "t1"}]},
                       "again": {"topic": "t1", "leave_out": "repeat", "same_as": "ab"}}})
    assert {b.text for b in topics.read_page(ws, "t1").notes} == {"alpha", "beta", "Same as alpha"}
    assert not topics.read_history(ws, "t1").notes


def test_a_join_stopped_after_it_copied_history_leaves_one(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    for n in ("a", "b"):
        topics.add_notes(ws, n, [topics.make_note(f"Fact {n}"), topics.make_note(f"Gone {n}")], title=n, when=f"Before {n}")
        topics.retire(ws, f"gone-{n}")
    put(ws, "topics/history/b.md", get(ws, "topics/history/b.md") + "\nWords of my own.\n")
    before = inventory(ws)
    with monkeypatch.context() as m:
        m.setattr(topics, "_remove", lambda path, *a, _real=topics._remove: (_ for _ in ()).throw(Killed())
                  if "history" in path else _real(path, *a))
        m.setattr(topics, "write_page", lambda page, *a, _real=topics.write_page, **k: (_ for _ in ()).throw(Killed())
                  if page.path == topics.history_path(ws, "b") else _real(page, *a, **k))
        with pytest.raises(Killed):
            topic_tidy._join(ws, "a", topics.read_page(ws, "b"))
    assert inventory(ws) != before
    topic_move.settle(ws)
    assert inventory(ws) == before
    assert {b.id for b in topics.read_history(ws, "a").notes} == {"gone-a", "gone-b"}
    assert "Words of my own." in get(ws, "topics/history/b.md")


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
    topics.update_state(ws, format=2, adopted="2026-12-26")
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


# --- topics -----------------------------------------------------------------

def big_topic(ws, monkeypatch, n=20):
    """A topic whose list is too long, with nothing new to compare."""
    monkeypatch.setattr(topic_tidy, "LIST_TOKENS", 600)
    ids = topics.add_notes(ws, "big", [topics.make_note(f"Fact big {i} " + "word " * 220) for i in range(n)],
                           title="Big", when="Before big things")
    compared(ws, ids)
    topics.reconcile(ws)
    return ids


def divided(ids, **more):
    """An answer that puts these notes in a new part."""
    return {"new_parts": [{"name": "two", "when": "Before two."}], "notes": {i: "two" for i in ids}, **more}


def in_part(ws, name, part):
    return {b.id for b in topics.read_page(ws, name).notes if b.fields.get("part") == part}


def rows(ws, name, file="_list.md"):
    return [ln for ln in get(ws, f"topics/{name}/{file}").split("\n") if ln.startswith(("- ", "* "))]


def test_an_older_build_takes_no_line_of_a_part_for_a_note(tmp_path, monkeypatch):
    """The build before parts looks for ``- `` notes in every file of a topic
    it does not know and in the loose files, and moves them to the tray."""
    ws = started(str(tmp_path))
    ids = big_topic(ws, monkeypatch)
    run(ws, divided(ids[:10]))
    monkeypatch.setattr(topics, "INDEX_LINES", 1)
    topics.add_notes(ws, "small", [topics.make_note("One")], title="Small", when="Before small things")
    topics.refresh(ws)
    for rel, n in (("big/_list-two.md", 10), ("_all.md", 2)):
        text = get(ws, f"topics/{rel}")
        assert text.count("→ `") == n and not [b for b in topics._notes_in(text)[2] if b.prefix.startswith("-")], rel


def test_a_project_of_the_build_before_parts_opens_as_it_is(tmp_path, monkeypatch):
    """Topic folders with ``compared`` ids and two topics an earlier divide
    made: nothing is written, and no compared note is asked about again."""
    ws = started(str(tmp_path))
    put(ws, "INDEX.md", "# INDEX\n\n- `src/` — the code\n")
    for name in ("one", "second-half", "small"):
        topics.add_notes(ws, name, [topics.make_note(f"Fact {name} {i}", also="one" if i == 1 and name == "small" else "")
                                    for i in range(12)], title=name.title(), when=f"Before {name}")
    topics.add_notes(ws, "small", [topics.make_note("Ask first", kind="rule"), topics.make_note("Not twice", before="tagging")])
    topics.retire(ws, topics.read_page(ws, "one").notes[-1].id)
    tray(ws, 3)
    topics.refresh(ws)
    ids = [b.id for p in topics.pages(ws) for b in p.notes]
    topics.update_state(ws, fresh=None, compared=ids, index_step=1, index_done=[90, 3500])
    was, notes = tree(ws), inventory(ws)
    restart(ws)
    topic_move.first_use(ws)
    assert tree(ws) == was and topics.topic_names(ws) == ["one", "second-half", "small"]
    assert topic_tidy.next_job(ws) is None and topics.locate(ws, ids).keys() == set(ids)
    new = topics.add_notes(ws, "one", [topics.make_note(f"New {i}") for i in range(9)])
    assert topic_tidy.next_job(ws) is None and topics.read_state(ws)["compared"] == ids        # an older build still reads it
    new += topics.add_notes(ws, "one", [topics.make_note("New 9")])
    job = topic_tidy.next_job(ws)
    assert job.key == "compare:one" and [i for i in (*ids, *new) if f"[{i}]" in job.prompt.split("New notes:")[1]] == new
    monkeypatch.setattr(topic_tidy, "LIST_TOKENS", 100)
    assert run(ws, {"new_parts": [{"name": n, "when": f"Before {n}"} for n in "ab"],
                    "notes": {i: "ab"[k % 2] for k, i in enumerate([*ids, *new])}}) == ("divide:one", True)
    assert {p for p in was if not topics.is_built(os.path.basename(p))} <= tree(ws).keys() and notes.keys() <= inventory(ws).keys()


def test_a_full_topic_divides_its_list_and_moves_no_file(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    ids = big_topic(ws, monkeypatch)
    put(ws, "topics/big/Named by an agent.md", "- Fact with a name\n  <!--mem id:named created:2026-01-01-->\n")
    rule, warning = topics.add_notes(ws, "big", [topics.make_note("Ask me first", ["in every case"], kind="rule"),
                                                 topics.make_note("Never by hand", before="doing it")])
    other = topics.add_notes(ws, "small", [topics.make_note("Goes along", also="big")], title="Small", when="Before small things")
    compared(ws, [rule, warning, *other])
    topic_move.first_use(ws)
    before, index = inventory(ws), get(ws, "INDEX.md")
    names = {p for p in tree(ws) if not topics.is_built(os.path.basename(p))}
    job = topic_tidy.next_job(ws)
    assert job.key == "divide:big"
    assert all(f"[{i}]" in job.prompt for i in (*ids, "named")) and "word " * 60 not in job.prompt
    assert not any(f"[{i}]" in job.prompt for i in (rule, warning, *other))
    assert ".md" not in job.prompt and "→" not in job.prompt
    reply = {"new_parts": [{"name": "Signing!", "when": "Before signing a build."}, {"name": "发布", "when": "发布之前"},
                           {"name": "unused", "when": "Before nothing"}, {"name": "no-when"}],
             "notes": {**{i: "Signing!" for i in ids[:10]}, "named": "Signing!", **{i: "发布" for i in ids[10:19]},
                       ids[19]: "a part nobody named", rule: "Signing!", "made-up": "Signing!"}}
    assert asyncio.run(topic_tidy.run_job(ws, job, answer(reply)))
    page = topics.read_page(ws, "big")
    zh = next(p for p in topics.parts_of(page) if p.startswith("topic-"))
    assert topics.parts_of(page) == {"signing": "Before signing a build.", zh: "发布之前"} and page.when == "Before big things"
    assert in_part(ws, "big", "signing") == {*ids[:10], "named"} and in_part(ws, "big", zh) == set(ids[10:19])
    assert inventory(ws) == before and get(ws, "INDEX.md") == index and topics.topic_names(ws) == ["big", "small"]
    assert {p for p in tree(ws) if not topics.is_built(os.path.basename(p))} == names
    first = get(ws, "topics/big/_list.md").split("\n")
    assert first[:5] == [f"- Ask me first → `{rule}.md`", "  in every case",
                         "- Before signing a build (11 notes). → `_list-signing.md`", f"- 发布之前 (9 notes). → `_list-{zh}.md`",
                         f"- Never by hand → `{warning}.md`"]
    assert first[5].endswith(f"→ `{ids[19]}.md`") and first[6:] == [f"- Goes along → `../small/{other[0]}.md`", ""]
    signing = rows(ws, "big", "_list-signing.md")
    assert len(signing) == 11 and "* Fact with a name → `Named by an agent.md`" in signing
    assert len(rows(ws, "big", f"_list-{zh}.md")) == 9
    assert sum(len(rows(ws, "big", n)) for n in os.listdir(topics.topic_dir(ws, "big")) if topics.is_built(n)) == 2 + 24
    restart(ws)
    was = tree(ws)
    topic_move.first_use(ws)                                      # no row of a part became a note
    assert tree(ws) == was and topic_tidy.next_job(ws) is None


@pytest.mark.parametrize("reply", [
    lambda ids: divided([]), lambda ids: divided(ids), lambda ids: divided(["made-up"]), lambda ids: divided([], notes=ids),
    lambda ids: divided(ids, new_parts=[{"name": "two", "when": ""}]), lambda ids: divided(ids[:9], new_parts=[]), lambda ids: {},
    lambda ids: divided(ids, new_parts=[{"name": n, "when": f"Before {n}"} for n in ("one", "two")]),
    lambda ids: {"new_parts": [{"name": n, "when": f"Before {n} " + "and more " * 20} for n in ("one", "two")],
                 "notes": {ids[0]: "one", ids[1]: "two"}}])
def test_a_division_that_makes_no_list_shorter_changes_nothing(tmp_path, monkeypatch, reply):
    """None or nearly none placed, all in one part, parts without a when line."""
    ws = started(str(tmp_path))
    ids = big_topic(ws, monkeypatch)
    was = tree(ws)
    assert run(ws, reply(ids)) == ("divide:big", False)
    assert tree(ws) == was and topics.read_state(ws)["failed"]["divide:big"]["bad"] == 1


def test_a_part_that_is_full_is_divided_too_and_one_without_notes_is_not_shown(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    ids = big_topic(ws, monkeypatch, 24)
    assert run(ws, divided(ids[:20])) == ("divide:big", True)
    job = topic_tidy.next_job(ws)
    assert job.key == "divide:big/two" and "two: Before two." in job.prompt
    assert f"[{ids[0]}]" in job.prompt and f"[{ids[21]}]" not in job.prompt
    assert run(ws, {"new_parts": [], "notes": {i: "two" for i in ids}}) == ("divide:big/two", False)       # they all stay
    assert run(ws, {"new_parts": [{"name": "three", "when": "Before three"}],
                    "notes": {**{i: "two" for i in ids[:9]}, **{i: "three" for i in ids[9:18]}}}) == ("divide:big/two", True)
    assert [len(in_part(ws, "big", p)) for p in ("two", "three")] == [9, 9]
    assert sum(ln.endswith(f"`{ids[18]}.md`") for ln in rows(ws, "big")) == 1
    topics.drop_notes(ws, "big", [b for b in topics.read_page(ws, "big").notes if b.fields.get("part") == "three"])
    assert "_list-three.md" not in get(ws, "topics/big/_list.md")
    assert sorted(n for n in os.listdir(topics.topic_dir(ws, "big")) if topics.is_built(n)) == ["_list-two.md", "_list.md"]


def test_a_note_that_starts_to_warn_leaves_its_part_for_the_first_list(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    ids = big_topic(ws, monkeypatch)
    run(ws, divided(ids[:10]))
    b = next(b for b in topics.read_page(ws, "big").notes if b.id == ids[0])
    topics.change_note(ws, "big", b, topics.set_labels(b.lines, {"before": "tagging"}))
    assert ids[0] in rows(ws, "big")[1] and not any(ids[0] in ln for ln in rows(ws, "big", "_list-two.md"))
    assert "(9 notes)" in rows(ws, "big")[0]


def test_a_very_long_list_is_asked_about_in_pieces(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    ids = big_topic(ws, monkeypatch, 40)
    monkeypatch.setattr(topic_tidy, "PLAN_TOKENS", 900)
    asked = []
    while (job := topic_tidy.next_job(ws)) is not None:
        mine = [i for i in ids if f"[{i}]" in job.prompt]
        assert 2 <= len(mine) < 25 and len(asked) < 20
        asked.append(job.key)
        n = len(asked)
        assert asyncio.run(topic_tidy.run_job(ws, job, answer({
            "new_parts": [{"name": f"p{n}{x}", "when": f"Before {n}{x}"} for x in "ab"],
            "notes": {i: f"p{n}{'ab'[k % 2]}" for k, i in enumerate(mine)}})))
    assert len(asked) > 1 and len(inventory(ws)) == 40


def test_two_records_land_while_a_division_is_applied(tmp_path, monkeypatch):
    """One while the model thinks, one between reading a topic and writing it."""
    from agent_os.agent import memory_editor
    ws = started(str(tmp_path))
    ids = big_topic(ws, monkeypatch)
    before = all_words(ws)
    job = topic_tidy.next_job(ws)

    def record(text):
        topics.add_notes(ws, "big", [topics.make_note(text)])
        topics.reconcile(ws)

    real, late = topics._replace, []

    def replace(path, *a, **k):
        if not late:
            late.append(1)                        # an agent's own tool, no lock
            put(ws, "topics/big/by-hand.md", "- Written by hand in between\n")
        return real(path, *a, **k)

    async def go():
        async def ask(_prompt):
            async with memory_editor.record_lock(ws):
                record("Learned while the model was thinking")
            return json.dumps(divided(ids[:10]))
        monkeypatch.setattr(topics, "_replace", replace)
        ok = await topic_tidy.run_job(ws, job, ask)
        async with memory_editor.record_lock(ws):
            record("Learned right after")
        return ok
    assert asyncio.run(go()) and late
    assert before <= all_words(ws)
    assert in_part(ws, "big", "two") == set(ids[:10])
    said = {topics.words(b) for b in topics.read_page(ws, "big").notes}
    assert {"Learned while the model was thinking", "Written by hand in between", "Learned right after"} <= said


def test_two_records_waiting_for_the_lock_while_a_division_is_applied(tmp_path, monkeypatch):
    from agent_os.agent import memory_editor
    ws = started(str(tmp_path))
    ids = big_topic(ws, monkeypatch)
    job = topic_tidy.next_job(ws)

    async def go():
        async def record(n):
            async with memory_editor.record_lock(ws):
                await asyncio.to_thread(topics.add_notes, ws, "big", [topics.make_note(f"Record {n}")])
        tasks = [asyncio.create_task(topic_tidy.run_job(ws, job, answer(divided(ids[:10])))),
                 *(asyncio.create_task(record(n)) for n in (1, 2))]
        return await asyncio.gather(*tasks)
    assert asyncio.run(go())[0]
    assert {"Record 1", "Record 2"} <= all_words(ws)
    assert len(topics.read_page(ws, "big").notes) == 22 and in_part(ws, "big", "two") == set(ids[:10])


# --- the check around every change ----------------------------------------------

def two_topics(ws):
    started(ws)
    put(ws, "topics/a/_topic.md", b"---\r\nformat: 2\r\ntitle: A\r\nwhen: Before a\r\nmine: kept\r\n---\r\n")
    put(ws, "topics/a/one.md", b"\xef\xbb\xbf- One\r\n  <!--mem id:one created:2026-01-01 odd:x-->\r\n  - detail  two\r\n")
    topics.add_notes(ws, "b", [topics.make_note("Two", id="two")], title="B", when="Before b")
    tray(ws, 2)
    topics.reconcile(ws)
    return topics.read_page(ws, "a").notes[0]


def test_an_undone_change_puts_back_bytes_folders_and_topics(tmp_path):
    ws = str(tmp_path)
    one = two_topics(ws)
    was, state = tree(ws), topics.read_state(ws)
    with pytest.raises(ZeroDivisionError), topic_tidy.guarded(ws):
        topics.add_notes(ws, "made", [one.lines], title="Made", when="Before made")
        topics.drop_notes(ws, "a", [one])                     # its last note: the topic goes
        topics.retire(ws, "two")
        topics.reconcile(ws)
        assert topics.topic_names(ws) == ["made"]
        1 / 0
    assert tree(ws) == was and topics.read_state(ws) == state
    assert sorted(os.listdir(topics.topics_dir(ws))) == ["_tray.md", "a", "b"]


def test_an_undone_topic_stays_when_somebody_put_a_note_in_it(tmp_path):
    ws = str(tmp_path)
    one = two_topics(ws)
    with pytest.raises(ZeroDivisionError), topic_tidy.guarded(ws):
        topics.add_notes(ws, "made", [one.lines], title="Made", when="Before made")
        put(ws, "topics/made/theirs.md", "- Theirs\n")
        1 / 0
    made = topics.read_page(ws, "made")
    assert [b.text for b in made.notes] == ["Theirs"] and made.when == "Before made"
    assert "Theirs" in get(ws, "topics/made/_list.md") and "One" not in get(ws, "topics/made/_list.md")


@pytest.mark.parametrize("what,change", [
    ("lost", lambda ws, b: topics.drop_notes(ws, "a", [b])),
    ("changed", lambda ws, b: topics.change_note(ws, "a", b, ["- Other words", *b.lines[1:]])),
    ("twice", lambda ws, b: topics.add_notes(ws, "b", [b.lines])),
    ("twice", lambda ws, b: topics.add_history(ws, "a", [b.lines])),
    ("only another", lambda ws, b: topics.drop_notes(ws, topics.TRAY, [
        x for x in topics.read_page(ws, topics.TRAY).notes if x.id == "twin"]))])
def test_a_lost_a_changed_and_a_doubled_note_are_caught(tmp_path, what, change):
    ws = str(tmp_path)
    one = two_topics(ws)
    topics.add_notes(ws, topics.TRAY, [topics.make_note("Note number 0", id="twin")])
    topics.reconcile(ws)
    was = tree(ws)
    with pytest.raises(topic_move.MoveFailed, match=what), topic_tidy.guarded(ws):
        change(ws, one)
    assert tree(ws) == was


def test_a_change_that_would_lose_a_note_is_undone(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    ids = tray(ws, 10)
    topics.add_notes(ws, "t1", [topics.make_note("x")], title="T1", when="Before t1")
    job = topic_tidy.next_job(ws)
    was = tree(ws)
    monkeypatch.setattr(topics, "add_notes", lambda *a, **k: [])       # the bug
    assert asyncio.run(topic_tidy.run_job(ws, job, answer({"notes": {i: {"topic": "t1"} for i in ids}}))) is False
    assert tree(ws) == was


# --- somebody saves a file while a job writes ---------------------------------

def busy_project(ws, kind, monkeypatch):
    """A project whose next job is of ``kind``, and the answer to it."""
    if kind == "old":
        old_project(ws, 3, live=12, gone=6)
        topic_move.adopt(ws)
        run(ws, {"topics": [{"name": "t1", "title": "T1", "when": "Before t1"}, {"name": "t2", "title": "T2", "when": "Before t2"}]})
        return StandIn(3)
    started(ws)
    put(ws, "INDEX.md", "# INDEX\n\n- `src/` — the code\n- `web/` — the pages\n")
    for i in range(4):
        topics.add_notes(ws, f"small{i}", [topics.make_note(f"Small fact {i}.{k}", ["more of it"], also="small0" if i else "")
                                           for k in range(2)], title=f"S{i}", when=f"Before {i}")
    if kind == "tray":
        tray(ws, 10)
    elif kind == "divide":
        big_topic(ws, monkeypatch, 14)
    elif kind == "compare":
        topics.add_notes(ws, "small1", [topics.make_note(f"Newer {k}", before="doing it" if k == 1 else "") for k in range(10)])
    elif kind.startswith("index"):
        monkeypatch.setattr(topics, "INDEX_LINES", 3)
        compared(ws, [b.id for p in topics.pages(ws) for b in p.notes])
        topics.update_state(ws, files_done={"index:files": None, "index:join": [99, 9999]}[kind])
    topics.reconcile(ws)
    return StandIn(5)


def lines_of(ws):
    """Every line a person could read in the memory files, by file."""
    return {p: raw.decode("utf-8") for p, raw in tree(ws).items() if not topics.is_built(os.path.basename(p))}


HAND = {
    "a new note": lambda t: t.rstrip("\n") + "\n- Typed by hand just now\n",
    "a new note on top": lambda t: t.replace("\n- ", "\n- Typed by hand just now\n- ", 1),
    "a paragraph": lambda t: t.rstrip("\n") + "\n\nTyped by hand just now, on its own.\n",
    "other words in a note": lambda t: t.replace("\n- ", "\n- Typed by hand just now: ", 1),
    "other words in every note": lambda t: t.replace("\n- ", "\n- Typed by hand just now: "),
}


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("hand", HAND)
@pytest.mark.parametrize("kind", ["old", "tray", "divide", "compare", "index:files", "index:join"])
def test_what_somebody_saves_while_a_job_writes_is_never_undone(tmp_path, kind, hand, fails):
    """The save lands before every write of the job in turn, on each kind of
    file; the job then goes through or fails at its end."""
    turned_back, went_through = 0, 0
    for at in (*range(20), *range(20, 200, 3)):
        r = random.Random(f"{kind}{hand}{at}")
        ws = str(tmp_path / f"p{at}")
        with pytest.MonkeyPatch.context() as m:
            model = busy_project(ws, kind, m)
            job = topic_tidy.next_job(ws)
            assert job.key.startswith(kind)
            before, was = all_words(ws), lines_of(ws)
            count, saved = [0], []

            def meddle():
                count[0] += 1
                if count[0] == at + 1:
                    files = [p for p, t in sorted(lines_of(ws).items()) if "/history/" not in p
                             and (p.endswith("INDEX.md") or "\n- " in "\n" + t)]
                    path = r.choice(files)
                    # An editor saves what it has open: the text now, or the text from before the job.
                    text = was[path] if path in was and r.random() < 0.4 else open(path, encoding="utf-8").read()
                    new = HAND[hand](text)
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(new)
                    saved.append((path, text, new))

            replace, remove, wrong = topics._replace, topics._remove, topic_tidy._wrong
            m.setattr(topics, "_replace", lambda *a, **k: (meddle(), replace(*a, **k))[1])
            m.setattr(topics, "_remove", lambda *a, **k: (meddle(), remove(*a, **k))[1])

            def last_check(*a):
                if fails:
                    raise OSError("disk full")
                return wrong(*a)
            m.setattr(topic_tidy, "_wrong", last_check)
            ok = asyncio.run(topic_tidy.run_job(ws, job, model))
            m.setattr(topic_tidy, "_wrong", wrong)
            m.setattr(topics, "_replace", replace)
            m.setattr(topics, "_remove", remove)
        went_through += ok
        turned_back += not ok
        assert not (ok and fails)
        if not saved:
            break
        topic_move.settle(ws)
        path, text, new = saved[0]
        everything = "\n".join(lines_of(ws).values())
        typed = [ln.strip() for ln in new.split("\n") if "Typed by hand" in ln
                 and not topics._TOPIC_LINE_RE.search(ln)]          # those lines Orbital builds from the pages
        for ln in typed:
            assert ln in everything, (at, path)
        now = all_words(ws)
        # Every note is there but the ones the person reworded.
        reworded = {topics.words(b) for b in topics.parse_page(text.encode(), "", "").notes} - {
            topics.words(b) for b in topics.parse_page(new.encode(), "", "").notes}
        for n in before - reworded:
            assert n in now or topic_tidy._halves_there(ws, n), (at, path, n)
    assert not saved and at > 1
    assert turned_back if fails else went_through


def test_a_job_that_is_undone_alone_leaves_every_byte_as_it_was(tmp_path):
    for kind in ("old", "tray", "divide", "compare", "index:files", "index:join"):
        ws = str(tmp_path / kind.replace(":", "-"))
        with pytest.MonkeyPatch.context() as m:
            model = busy_project(ws, kind, m)
            job = topic_tidy.next_job(ws)
            state = topics.read_state(ws)
            was = tree(ws)
            m.setattr(topic_tidy, "_wrong", lambda *a: 1 / 0)
            assert not asyncio.run(topic_tidy.run_job(ws, job, model))
        assert tree(ws) == was
        now = topics.read_state(ws)
        assert {k: v for k, v in now.items() if k not in ("failed", "fails", "pause_until")} == state


def test_a_when_line_the_user_wrote_meanwhile_stays(tmp_path):
    ws = started(str(tmp_path))
    topics.add_notes(ws, "ci", [topics.make_note(f"Fact {i}") for i in range(10)], title="CI", when="Before CI")
    job = topic_tidy.next_job(ws)
    put(ws, "topics/ci/_topic.md", get(ws, "topics/ci/_topic.md").replace("when: Before CI", "when: Before MY things"))
    mine = get(ws, "topics/ci/_topic.md")
    assert not asyncio.run(topic_tidy.run_job(ws, job, answer({"when": "Before all of it"})))
    assert get(ws, "topics/ci/_topic.md") == mine


def test_comparing_retires_a_replaced_note_and_keeps_its_warning(tmp_path):
    ws = started(str(tmp_path))
    ids = topics.add_notes(ws, "ci", [
        topics.make_note("The runner is macos-14", before="changing the CI runner"),
        topics.make_note("The runner is macos-15"), topics.make_note("Builds take 20 min"),
        topics.make_note("Builds take 40 min"), topics.make_note("Same as another"),
        *(topics.make_note(f"More {i}") for i in range(5))],
        title="CI", when="Before CI work")
    ok = run(ws, {"replaced": [{"id": ids[0], "by": ids[1]}, {"id": ids[1], "by": ids[0]}],
                  "repeated": [{"id": ids[4], "same_as": "nope"}], "disagree": [[ids[2], ids[3]]],
                  "when": "Before changing CI"})
    assert ok == ("compare:ci", True)
    page = {b.id: b for b in topics.read_page(ws, "ci").notes}
    assert set(page) == set(ids[1:])
    assert page[ids[1]].fields["before"] == "changing the CI runner"      # the warning stays at the top of the list
    assert page[ids[2]].fields["disagrees"] == ids[3] and page[ids[3]].fields["disagrees"] == ids[2]
    gone = topics.read_history(ws, "ci").notes
    assert [(b.id, b.fields["replaced_by"]) for b in gone] == [(ids[0], ids[1])]
    assert "- Before changing CI. →" in get(ws, "INDEX.md")
    assert topic_tidy.next_job(ws) is None


def test_the_note_that_stays_takes_over_a_warning_and_keeps_its_own(tmp_path):
    ws = started(str(tmp_path))
    plain, own = topics.add_notes(ws, "ci", [topics.make_note("Erasing the runner loses the cache"),
                                             topics.make_note("Tag last", before="tagging")], title="CI", when="Before CI")
    compared(ws, [plain, own])
    new = topics.add_notes(ws, "ci", [topics.make_note(f"New {i}", before=f"act {i}") for i in range(10)])
    before = inventory(ws)
    assert run(ws, {"repeated": [{"id": new[0], "same_as": plain}, {"id": new[1], "same_as": own}]})[1]
    page = {b.id: b.fields.get("before") for b in topics.read_page(ws, "ci").notes}
    assert (page[plain], page[own]) == ("act 0", "tagging") and new[0] not in page
    assert inventory(ws) == before
    lines = [ln for ln in get(ws, "topics/ci/_list.md").split("\n") if ln.startswith("- ")]
    assert "Erasing the runner" in "\n".join(lines[:10])         # ten warnings lead, "New 0" is not one of them


@pytest.mark.parametrize("n,ok", [(10, True), (11, False)])
def test_one_answer_retires_no_more_old_notes_than_it_saw_new_ones(tmp_path, n, ok):
    ws = started(str(tmp_path))
    old = topics.add_notes(ws, "ci", [topics.make_note(f"Old {i}") for i in range(12)], title="CI", when="Before CI")
    compared(ws, old)
    new = topics.add_notes(ws, "ci", [topics.make_note(f"New {i}") for i in range(10)])
    topics.reconcile(ws)
    was = tree(ws)
    assert run(ws, {"replaced": [{"id": i, "by": new[0]} for i in old[:n]], "when": "Before something else"}) == ("compare:ci", ok)
    assert {b.id for b in topics.read_history(ws, "ci").notes} == (set(old[:n]) if ok else set())
    assert ok or tree(ws) == was


def test_comparing_shows_new_notes_in_full_and_the_rest_as_list_lines(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    old = topics.add_notes(ws, "ci", [topics.make_note(f"Old {i}", [f"old detail {i}"], created="2026-01-01") for i in range(8)],
                           title="CI", when="Before CI work")
    compared(ws, old)
    new = topics.add_notes(ws, "ci", [topics.make_note(f"New {i}", ["new detail " * 60]) for i in range(10)])
    monkeypatch.setattr(topic_tidy, "BATCH_TOKENS", 1000)       # room for two or three of the new ones
    asked = []
    while (job := topic_tidy.next_job(ws)) is not None:
        listed, full = job.prompt.split("Other notes:")[1].split("New notes:")
        mine = [i for i in new if f"[{i}]" in full]
        assert mine and len(mine) < 10 and not set(mine) & set(asked)
        assert all(f"[{i}]" in listed for i in {b.id for b in topics.read_page(ws, "ci").notes} - set(mine)) and "detail" not in listed
        # Neither a pair of old notes nor "repeated" on a note seen as one line counts.
        assert asyncio.run(topic_tidy.run_job(ws, job, answer({
            "replaced": [{"id": old[0], "by": old[1]}, *([{"id": old[2], "by": mine[0]}] if not asked else [])],
            "repeated": [{"id": old[3], "same_as": mine[0]}], "disagree": [[old[4], old[5]]]})))
        asked += mine
        assert set((topics.read_state(ws).get("fresh") or {}).get("ci", ())) == set(new) - set(asked)
    assert sorted(asked) == sorted(new)
    assert "comparing" not in topics.read_state(ws)
    assert [b.id for b in topics.read_history(ws, "ci").notes] == [old[2]]
    assert not any(b.fields.get("disagrees") for b in topics.read_page(ws, "ci").notes)


def test_one_question_compares_ten_new_notes_and_places_them_in_parts(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    ids = big_topic(ws, monkeypatch)
    run(ws, {"new_parts": [{"name": n, "when": f"Before {n}"} for n in ("one", "two")],
             "notes": {i: ("one", "two")[k % 2] for k, i in enumerate(ids)}})
    put(ws, "topics/big/My own name.md", "- Named by hand\n")
    topics.add_notes(ws, "small", [topics.make_note("Goes along", also="big")], title="Small", when="Before small things")
    new = topics.add_notes(ws, "big", [topics.make_note(f"New {i}", before="acting" if i == 0 else "") for i in range(8)])
    topic_move.first_use(ws)
    assert topic_tidy.next_job(ws) is None                                    # nine are not asked about
    assert [ln.split(" →")[0] for ln in rows(ws, "big")] == [
        "- Before one (10 notes).", "- Before two (10 notes).", "- New 0", "- Named by hand",
        *(f"- New {i}" for i in range(1, 8)), "- Goes along"]
    new += topics.add_notes(ws, "big", [topics.make_note("New 8")])
    job = topic_tidy.next_job(ws)
    assert job.key == "compare:big" and "one: Before one\ntwo: Before two" in job.prompt
    assert ".md" not in job.prompt and "→" not in job.prompt and job.prompt.count(f"[{ids[0]}]") == 1
    assert run(ws, {"repeated": [{"id": new[8], "same_as": new[7]}], "parts": {
        new[0]: "one", new[1]: "one", new[2]: "two", new[3]: "three", new[4]: 5, ids[0]: "two", "named-by-hand": "two", new[8]: "one"}})[1]
    assert in_part(ws, "big", "one") == {*ids[::2], new[1]} and in_part(ws, "big", "two") == {*ids[1::2], new[2], "named-by-hand"}
    assert [ln.split(" →")[0] for ln in rows(ws, "big")] == [
        "- Before one (11 notes).", "- Before two (12 notes).", "- New 0", *(f"- New {i}" for i in range(3, 8)),
        "- Goes along", "- Replaced notes of this topic"]
    assert "* Named by hand → `My own name.md`" in rows(ws, "big", "_list-two.md")
    assert topic_tidy.next_job(ws) is None and topics.read_state(ws)["fresh"].keys() == {"small"}


def test_a_topic_that_is_not_divided_is_not_asked_about_parts(tmp_path):
    ws = started(str(tmp_path))
    topics.add_notes(ws, "ci", [topics.make_note(f"Fact {i}") for i in range(10)], title="CI", when="Before CI")
    assert '"parts"' not in topic_tidy.next_job(ws).prompt


# --- the index --------------------------------------------------------------

def test_a_long_index_is_shortened_in_two_steps(tmp_path):
    ws = started(str(tmp_path))
    put(ws, "INDEX.md", "# INDEX\n\n- `web/ci.yml` — the pipeline\n")
    for i in range(90):
        topics.add_notes(ws, f"t{i:02}", [topics.make_note(f"Fact {i}")],
                         title=f"Topic {i}", when=f"Before thing {i}", today=f"2026-01-{1 + i % 28:02}")
    topics.reconcile(ws)
    notes = all_words(ws)
    assert "topics/_all.md" in get(ws, "INDEX.md") and get(ws, "topics/_all.md").count("\n") == 90
    jobs = [k for k, ok in drain(ws, StandIn(1)) if ok]
    assert jobs == ["index:files", "index:join"]
    assert_nothing_lost(ws, notes)
    index = get(ws, "INDEX.md")
    assert len(topics.topic_names(ws)) <= 80 and "_all.md" not in index and not os.path.exists(topics.all_path(ws))
    assert "web/ci.yml" not in index
    assert "`web/ci.yml` — the pipeline" in all_words(ws)
    assert all(f"/{n}/_list.md" in index for n in topics.topic_names(ws))


def test_topics_join_only_when_their_lists_fit_in_one(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    for name, n in (("a", 1), ("b", 1), ("c", 6), ("d", 1), ("mine", 1)):       # long notes, short lists: that is what counts
        topics.add_notes(ws, name, [topics.make_note(f"Fact {name} {i} " + "x" * 100, ["word " * 400]) for i in range(n)],
                         title=name.upper(), when=f"Before {name}")
    topics.add_notes(ws, "d", [topics.make_note("Points there", also="b,c")])
    put(ws, "topics/mine/by-me.md", "Text of my own, no note.\n")
    topics.reconcile(ws)
    compared(ws, [b.id for p in topics.pages(ws) for b in p.notes])
    monkeypatch.setattr(topics, "INDEX_LINES", 3)
    monkeypatch.setattr(topic_tidy, "LIST_TOKENS", 260)
    before = inventory(ws)
    job = topic_tidy.next_job(ws)
    assert job.key == "index:join" and "mine (list" not in job.prompt
    assert asyncio.run(topic_tidy.run_job(ws, job, answer({"join": [
        {"into": "c", "from": ["d"], "title": "Too long", "when": "Before both"},
        {"into": "a", "from": ["b", "mine"], "title": "A and B", "when": "Before a or b"}]})))
    assert topics.topic_names(ws) == ["a", "c", "d", "mine"] and inventory(ws) == before
    assert topics.read_page(ws, "a").when == "Before a or b"
    assert "Points there" in get(ws, "topics/a/_list.md")
    assert next(b for b in topics.read_page(ws, "d").notes if b.text == "Points there").fields["also"] == "a,c"


def even_topics(ws, monkeypatch, share):
    """Four topics, each with a list of about ``share`` of the limit, and an index that is too long."""
    for i in range(4):
        topics.add_notes(ws, f"t{i}", [topics.make_note(f"Fact {i}.{k} " + "x" * 100) for k in range(6)],
                         title=f"T{i}", when=f"Before {i}")
    compared(ws, [b.id for p in topics.pages(ws) for b in p.notes])
    topics.reconcile(ws)
    monkeypatch.setattr(topics, "INDEX_LINES", 3)
    monkeypatch.setattr(topic_tidy, "LIST_TOKENS", int(topic_tidy.list_tokens(ws, "t0") / share))


def test_a_joined_topic_has_room_for_more_notes_before_it_is_divided(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    even_topics(ws, monkeypatch, 0.25)
    job = topic_tidy.next_job(ws)
    assert job.key == "index:join" and f"at most {int(topic_tidy.LIST_TOKENS * 0.6)} tokens" in job.prompt
    assert asyncio.run(topic_tidy.run_job(ws, job, answer({"join": [
        {"into": "t0", "from": ["t1", "t2"], "title": "Three", "when": "Before three"},       # 75% of the limit
        {"into": "t3", "from": ["t1"], "title": "Two", "when": "Before two"}]})))
    assert topics.topic_names(ws) == ["t0", "t2", "t3"]
    ids = topics.add_notes(ws, "t3", [topics.make_note(f"Later {k} " + "x" * 100) for k in range(6)])
    compared(ws, ids)
    assert not list(topic_tidy._divide_jobs(ws, "t3"))


def test_a_divided_topic_joins_nothing_though_its_first_list_is_short(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    ids = big_topic(ws, monkeypatch)
    run(ws, {"new_parts": [{"name": n, "when": f"Before {n}"} for n in ("one", "two")],
             "notes": {i: ("one", "two")[k % 2] for k, i in enumerate(ids)}})
    for i in range(3):
        topics.add_notes(ws, f"t{i}", [topics.make_note(f"Fact {i}")], title=f"T{i}", when=f"Before {i}")
    topics.refresh(ws)
    assert topic_tidy.list_tokens(ws, "big") < 60 and topic_tidy.next_job(ws) is None
    monkeypatch.setattr(topics, "INDEX_LINES", 3)
    job = topic_tidy.next_job(ws)
    assert job.key == "index:join" and "t0 (list of" in job.prompt and "big" not in job.prompt
    before = inventory(ws)
    assert run(ws, {"join": [{"into": "t0", "from": ["t1", "big"], "title": "T", "when": "Before t"}]})[1]
    assert topics.topic_names(ws) == ["big", "t0", "t2"] and inventory(ws) == before


def test_a_topic_joined_into_another_keeps_no_part_of_its_own(tmp_path, monkeypatch):
    """A label left from an earlier division names nothing in the new topic."""
    ws = started(str(tmp_path))
    for n in "ab":
        topics.add_notes(ws, n, [topics.make_note(f"Fact {n}", part="gone")], title=n, when=f"Before {n}")
    assert [ln.split(" →")[0] for ln in rows(ws, "a")] == ["- Fact a"]
    topic_tidy._join(ws, "a", topics.read_page(ws, "b"))
    assert {ln.split(" →")[0] for ln in rows(ws, "a")} == {"- Fact a", "- Fact b"}


def test_no_question_about_joining_when_no_two_topics_fit(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    even_topics(ws, monkeypatch, 0.4)                 # two make 80% of a list
    assert topic_tidy.next_job(ws) is None


# --- failures ----------------------------------------------------------------

def clock(monkeypatch):
    now = [2_000_000_000.0]
    monkeypatch.setattr(topic_tidy, "time", SimpleNamespace(time=lambda: now[0]))
    return now


def test_a_useless_answer_changes_nothing_and_counts_against_its_job_alone(tmp_path, monkeypatch):
    ws, now = started(str(tmp_path)), clock(monkeypatch)
    topics.add_notes(ws, "ci", [topics.make_note(f"Fact {i}") for i in range(10)], title="CI", when="Before CI")
    tray(ws, 10)
    was = get(ws, "topics/_tray.md")
    for reply in ("no JSON", {"notes": 3}, {"notes": {}, "new_topics": 7}):     # no object, refused, breaks the reader
        assert run(ws, reply) == ("tray", False)
        assert not topic_tidy.paused(ws)
    assert get(ws, "topics/_tray.md") == was
    tray(ws, 1, 50)                                   # other notes, the same job: it still waits
    assert topic_tidy.next_job(ws).key == "compare:ci"
    now[0] += topic_tidy.GIVE_UP_S + 1
    assert run(ws, "again") == ("tray", False)
    assert topic_tidy.next_job(ws).key == "compare:ci"
    now[0] += topic_tidy.GIVE_UP_S + 1
    assert run(ws, {"notes": {}, "new_topics": []}) == ("tray", True)
    assert "failed" not in topics.read_state(ws)


@pytest.mark.parametrize("reply", [RuntimeError("limit reached"), asyncio.TimeoutError(), None, "", " \n"])
def test_when_no_answer_comes_the_project_waits_longer_each_time(tmp_path, monkeypatch, reply):
    ws, now = started(str(tmp_path)), clock(monkeypatch)
    tray(ws, 10)

    async def ask(_prompt):
        if isinstance(reply, Exception):
            raise reply
        return reply
    for wait in (1800, 3600, 7200):
        job = topic_tidy.next_job(ws)
        assert not asyncio.run(topic_tidy.run_job(ws, job, ask)) and job.unanswered
        assert topics.read_state(ws)["pause_until"] == now[0] + wait
        now[0] += wait
        assert not topic_tidy.paused(ws)
    assert topic_tidy.next_job(ws) is None
    tray(ws, 1, 50)                                   # other notes: asked again, as before
    assert run(ws, {"notes": {}, "new_topics": []}) == ("tray", True)
    assert not {"failed", "fails", "pause_until"} & set(topics.read_state(ws))


def test_a_full_disk_pauses_the_project_and_is_not_the_answers_fault(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    ids = tray(ws, 10)
    topics.add_notes(ws, "t1", [topics.make_note("x")], title="T1", when="Before t1")
    job = topic_tidy.next_job(ws)
    with monkeypatch.context() as m:
        m.setattr(topics, "add_notes", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
        assert not asyncio.run(topic_tidy.run_job(ws, job, answer({"notes": {i: {"topic": "t1"} for i in ids}})))
    assert topic_tidy.paused(ws) and job.unanswered


def test_a_job_an_older_build_gave_up_waits_as_it_did_there(tmp_path, monkeypatch):
    ws, now = started(str(tmp_path)), clock(monkeypatch)
    tray(ws, 10)
    topics.update_state(ws, failed={"tray": {"seen": topic_tidy.next_job(ws).seen, "n": 3, "at": now[0]}})
    assert topic_tidy.next_job(ws) is None
    tray(ws, 1, 50)
    assert topic_tidy.next_job(ws).key == "tray"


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
