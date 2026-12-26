"""Topic pages: format and store (agent_os/agent/topics.py)."""
import os
import re

import pytest

from agent_os.agent import state_blocks, topic_move, topics

ORBITAL = "orbital"


@pytest.fixture
def ws(tmp_path):
    (tmp_path / ORBITAL / "topics").mkdir(parents=True)
    return str(tmp_path)


def put(ws, name, text, sub="topics"):
    p = os.path.join(ws, ORBITAL, sub, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(text if isinstance(text, bytes) else text.encode("utf-8"))
    return p


def get(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def index(ws):
    return get(topics.index_path(ws))


HEAD = "---\nformat: 1\ntitle: Releasing\nwhen: Releasing a version\n---\n"


def note(text, **labels):
    return topics.make_note(text, **labels)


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


# --- pages ------------------------------------------------------------------

def test_new_notes_go_first_and_warnings_before_the_rest(ws):
    put(ws, "releasing.md", HEAD + "\n- Old warning\n  <!--mem id:w1 before:tagging-->\n- Old note\n  <!--mem id:n1-->\n")
    topics.add_notes(ws, "releasing", [note("New note"), note("New warning", before="publishing")])
    p = topics.read_page(ws, "releasing")
    assert [b.text for b in p.notes] == ["Old warning", "New warning", "New note", "Old note"]
    assert p.text.startswith(HEAD)


def test_a_hand_edited_page_keeps_everything_that_is_not_a_note(ws):
    body = "\n# My own heading\n\nSome prose I wrote.\n\n- One\n\n  detail after a blank line\n\n| a | b |\n"
    path = put(ws, "releasing.md", HEAD.replace("---\n", "---\nowner: me\n", 1) + body)
    topics.reconcile(ws)
    text = get(path)
    without = re.sub(r"\n  <!--mem .*?-->", "", text)
    assert without == HEAD.replace("---\n", "---\nowner: me\n", 1) + body
    topics.add_notes(ws, "releasing", [note("Two")])
    assert "owner: me" in get(path) and "Some prose I wrote." in get(path)


@pytest.mark.parametrize("text,when", [
    ("# Shipping\n\n- One\n", "Shipping"),
    ("- One\n", "how to ship"),
    ("---\ntitle: Shipping\nwhen: Before shipping\n\n- One\n", "Before shipping"),
    ("---\r\nformat: 1\r\nwhen: Before shipping\r\n---\r\n\r\n- One\r\n", "Before shipping"),
])
def test_missing_or_broken_header_is_still_indexed_and_keeps_its_note(ws, text, when):
    path = put(ws, "how-to-ship.md", text)
    topics.reconcile(ws)
    assert f"- {when}. → `orbital/topics/how-to-ship.md`" in index(ws)
    p = topics.read_page(ws, "how-to-ship")
    assert [b.text for b in p.notes] == ["One"] and p.notes[0].id
    assert "- One" in get(path)


def test_a_higher_format_number_is_read_and_never_rewritten(ws):
    text = HEAD.replace("format: 1", "format: 2") + "\n- One\n"
    path = put(ws, "releasing.md", text)
    topics.reconcile(ws)
    assert get(path) == text
    assert "Releasing a version" in index(ws)
    with pytest.raises(topics.ReadOnly):
        topics.add_notes(ws, "releasing", [note("Two")])
    assert not topics.retire(ws, "x")


def test_bytes_that_are_not_text_are_left_alone(ws):
    raw = HEAD.encode() + b"\n- caf\xe9 \xff\n"
    path = put(ws, "releasing.md", raw)
    topics.reconcile(ws)
    with open(path, "rb") as f:
        assert f.read() == raw
    assert "releasing.md" in index(ws)


def test_an_unreadable_page_keeps_its_index_line(ws, monkeypatch):
    path = put(ws, "releasing.md", HEAD + "\n- One\n")
    topics.reconcile(ws)
    line = next(ln for ln in index(ws).splitlines() if "releasing.md" in ln)
    real = topics._read_bytes
    monkeypatch.setattr(topics, "_read_bytes", lambda p: None if p == path else real(p))
    topics.reconcile(ws)
    assert line in index(ws)


def test_a_deleted_page_leaves_the_index_and_is_not_restored(ws):
    path = put(ws, "releasing.md", HEAD + "\n- One\n")
    topics.reconcile(ws)
    os.remove(path)
    topics.reconcile(ws)
    assert not os.path.exists(path) and "releasing.md" not in index(ws)


def test_ids_are_unique_in_the_whole_project(ws):
    put(ws, "DECISIONS_ARCHIVE.md", "# A\n\n- Same words\n  <!--mem id:same-words-->\n", sub="")
    put(ws, "releasing.md", HEAD + "\n- Same words\n")
    topics.reconcile(ws)
    assert topics.read_page(ws, "releasing").notes[0].id == "same-words-2"


def test_two_notes_with_one_id_and_different_words_both_stay(ws):
    put(ws, "a.md", HEAD + "\n- First\n  <!--mem id:x-->\n")
    put(ws, "b.md", HEAD + "\n- Second\n  <!--mem id:x-->\n- Third\n  <!--mem id:y-->\n- Fourth\n  <!--mem id:y-->\n")
    topics.reconcile(ws)
    a, b = topics.read_page(ws, "a").notes, topics.read_page(ws, "b").notes
    assert [n.text for n in a + b] == ["First", "Second", "Third", "Fourth"]
    assert len({n.id for n in a + b}) == 4


def test_a_copy_left_by_a_stopped_move_is_removed(ws):
    put(ws, "releasing.md", HEAD + "\n- One\n  <!--mem id:x kind:lesson-->\n")
    put(ws, "_tray.md", "- One\n  <!--mem id:x-->\n- Two\n  <!--mem id:y-->\n")
    topics.reconcile(ws)
    assert [b.id for b in topics.read_page(ws, "releasing").notes] == ["x"]
    assert [b.id for b in topics.read_page(ws, "_tray").notes] == ["y"]


def test_a_dropped_hidden_line_comes_back_with_the_note():
    prev = "- One\n  <!--mem id:x created:2026-01-01 touched:2026-01-01 before:tagging odd:1-->\n"
    out = topics.stamp_notes("- One\n  more\n", {"x"}, today="2026-02-02", prev=prev)
    b = state_blocks.parse(out)[1][0]
    assert b.id == "x" and b.fields["before"] == "tagging" and b.fields["odd"] == "1"
    assert b.fields["touched"] == "2026-02-02" and b.created == "2026-01-01"


def test_retire_moves_the_note_word_for_word(ws):
    put(ws, "releasing.md", HEAD + "\n- One\n  <!--mem id:x-->\n  - detail\n- Two\n  <!--mem id:y-->\n")
    assert topics.retire(ws, "x", replaced_by="y", today="2026-03-03")
    old = topics.read_history(ws, "releasing").notes[0]
    assert old.text == "One - detail" and old.fields["replaced_by"] == "y"
    assert [b.id for b in topics.read_page(ws, "releasing").notes] == ["y"]
    topics.refresh_index(ws)
    assert "`history/releasing.md`" in get(topics.page_path(ws, "releasing"))
    assert "history" not in index(ws)


def test_a_write_by_someone_else_is_not_overwritten(ws, monkeypatch):
    path = put(ws, "releasing.md", HEAD + "\n- One\n  <!--mem id:x-->\n")
    real, once = topics.insert_notes, []

    def slow(body, new):
        if not once:
            once.append(1)
            with open(path, "a", encoding="utf-8") as f:
                f.write("- From another agent\n")
        return real(body, new)
    monkeypatch.setattr(topics, "insert_notes", slow)
    topics.add_notes(ws, "releasing", [note("Mine")])
    assert [b.text for b in topics.read_page(ws, "releasing").notes] == ["Mine", "One", "From another agent"]


def test_topic_names():
    assert topics.new_topic_name("", "Releasing a version", ()) == "releasing-a-version"
    zh = topics.new_topic_name("发布", "发布新版本", ())
    assert re.fullmatch(r"topic-[0-9a-f]{6}", zh) and topics.valid_name(zh)
    assert topics.new_topic_name("", "发布 v2", ()).startswith("topic-")
    assert topics.new_topic_name("con", "发布", ()) != "con"
    assert topics.new_topic_name("releasing", "", ["Releasing"]) == "releasing-2"


# --- the index --------------------------------------------------------------

def test_index_lines_tray_and_key_part(ws):
    put(ws, "INDEX.md", "# INDEX\n\n## Key files\n- `CLAUDE.md` — how to build\n", sub="")
    put(ws, "releasing.md", HEAD + "\n- A\n  <!--mem id:a before:\"tagging a release\"-->\n- B\n  <!--mem id:b before:\"Tagging a release\"-->\n")
    topics.add_notes(ws, topics.TRAY, [note("Loose end", before="rebooting")])
    topics.refresh_index(ws)
    text = index(ws)
    assert text.startswith("# INDEX\n\n## Key files\n- `CLAUDE.md` — how to build\n\n<!--topics:start")
    assert "- Releasing a version. → `orbital/topics/releasing.md`" in text
    assert "- Loose end\n" in text
    assert "tagging a release" not in text.lower() and "rebooting" not in text   # warnings stay on the page
    assert text.rstrip().endswith("<!--topics:end-->")
    before = os.stat(topics.index_path(ws)).st_mtime_ns
    assert topics.refresh_index(ws) is False
    assert os.stat(topics.index_path(ws)).st_mtime_ns == before


def test_a_line_a_person_put_between_the_markers_is_kept(ws):
    put(ws, "releasing.md", HEAD + "\n- A\n")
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
        put(ws, f"{n}.md", HEAD.replace("Releasing a version", f"When {n}") + "\n- A\n")
    put(ws, "INDEX.md", "# INDEX\n- `x/` — X\n", sub="")
    topics.reconcile(ws)
    full = index(ws)
    put(ws, "INDEX.md", full[:full.index("topics/b.md")], sub="")
    topics.reconcile(ws)
    assert index(ws) == full


def test_grouped_pages_share_one_line(ws):
    for n in ("a", "b", "c"):
        group = "" if n == "c" else "group: Old work\n"
        put(ws, f"{n}.md", f"---\nformat: 1\ntitle: T{n}\nwhen: When {n}\n{group}---\n\n- N{n}\n  <!--mem id:{n} before:\"x\"-->\n")
    topics.reconcile(ws)
    text = index(ws)
    assert "- Old work: Ta; Tb → `orbital/topics/_group-old-work.md`" in text
    assert "topics/c.md" in text and "topics/a.md" not in text
    listing = get(topics.page_path(ws, "_group-old-work"))
    assert "`a.md`" in listing and "`b.md`" in listing and "`c.md`" not in listing
    os.remove(topics.page_path(ws, "a"))
    topics.reconcile(ws)
    assert not os.path.exists(topics.page_path(ws, "_group-old-work")) and "topics/b.md" in index(ws)


def test_also_puts_a_link_on_the_other_page(ws):
    put(ws, "a.md", HEAD + "\n- A fact for both\n  <!--mem id:x also:b-->\n")
    put(ws, "b.md", HEAD + "\n- B\n  <!--mem id:y-->\n")
    topics.reconcile(ws)
    b = topics.read_page(ws, "b")
    assert "* A fact for both → `a.md` in this folder" in b.body
    assert [n.id for n in b.notes] == ["y"]
    topics.add_notes(ws, "b", [note("B2")])
    topics.retire(ws, "x")
    topics.reconcile(ws)
    assert "A fact for both" not in get(b.path)


def test_history_that_no_page_links_to_is_in_the_index(ws):
    put(ws, "a.md", HEAD + "\n- A\n  <!--mem id:x-->\n- A2\n  <!--mem id:y-->\n")
    put(ws, "b.md", HEAD + "\n- B\n  <!--mem id:z-->\n")
    topics.add_notes(ws, topics.TRAY, [note("T")])
    topics.add_history(ws, "_unsorted", [note("Old")], title="not known")
    for i in ("x", "z", topics.read_page(ws, topics.TRAY).notes[0].id):
        assert topics.retire(ws, i)                         # b and the tray are gone, their history stays
    topics.reconcile(ws)
    line = [ln for ln in index(ws).splitlines() if "history/" in ln]
    assert line == [f"{topics.HISTORY_LINE} `orbital/topics/history/_tray.md`, "
                    "`orbital/topics/history/_unsorted.md`, `orbital/topics/history/b.md`"]
    assert "`history/a.md`" in get(topics.page_path(ws, "a"))
    # both marks deleted by hand: the line is built again, not kept twice
    put(ws, "INDEX.md", "\n".join(ln for ln in index(ws).split("\n") if "topics:" not in ln), sub="")
    topics.reconcile(ws)
    assert index(ws).count(topics.HISTORY_LINE) == 1


def test_a_line_a_person_put_among_the_links_of_a_page_is_kept(ws):
    put(ws, "a.md", HEAD + "\n- A\n  <!--mem id:x also:b-->\n")
    put(ws, "b.md", HEAD + "\n- B\n  <!--mem id:y-->\n")
    topics.reconcile(ws)
    path = topics.page_path(ws, "b")
    put(ws, "b.md", get(path).replace("See also:", "See also:\n- My own note\n* My own star line\nand prose"))
    topics.reconcile(ws)
    text = get(path)
    assert [b.text for b in topics.read_page(ws, "b").notes][:2] == ["B", "My own note"]
    assert "* My own star line" in text and "and prose" in text and text.index("and prose") < text.index(topics.LINKS_OPEN)
    assert text.count("A → `a.md`") == 1
    topics.reconcile(ws)
    assert get(path) == text


def test_the_tray_file_leaves_with_its_last_note(ws):
    topics.add_notes(ws, topics.TRAY, [note("One")])
    topics.drop_notes(ws, topics.TRAY, topics.read_page(ws, topics.TRAY).notes)
    assert not os.path.exists(topics.page_path(ws, topics.TRAY))


def test_only_tidy_can_create_a_topic(ws):
    with pytest.raises(FileNotFoundError):
        topics.add_notes(ws, "releasing", [note("One")])


def test_off_by_default_and_per_project(ws, monkeypatch):
    topics.update_state(ws, adopted="2026-12-26")
    monkeypatch.setattr(topics, "ENABLED", False)
    assert not topics.active(ws)
    monkeypatch.setattr(topics, "ENABLED", True)
    assert topics.active(ws)
    put(ws, topics.STATE_FILENAME, "{broken", sub="")
    assert not topics.active(ws)


def test_file_history_tracks_topic_pages_but_not_the_rest_of_orbital(ws):
    from agent_os.history import rules
    put(ws, "releasing.md", HEAD)
    put(ws, "releasing.md", HEAD, sub="topics/history")
    assert rules.list_topic_pages(ws) == ["orbital/topics/history/releasing.md", "orbital/topics/releasing.md"]
    for rel in rules.list_topic_pages(ws):
        assert not rules.is_denied(rel) and not rules.is_layer1(rel)
    for rel in ("orbital/sessions/a.md", "orbital/backups/topics/a.md", "orbital/topics/x/a.md", "orbital/.topics.json"):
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
