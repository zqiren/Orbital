"""Topics on Windows (agent_os/agent/topics.py and topic_*.py): files
with CRLF, bytes in the system's code page, and paths with ``\\``. Windows is
imitated, so these run and mean the same on every system."""
import codecs
import os

import pytest

from agent_os.agent import agent_notes, topic_import, topic_tidy, topic_views, topics
from agent_os.utils import text_io

HEAD = "---\nformat: 2\ntitle: Releasing\nwhen: Releasing a version\n---\n"
INDEX = "# INDEX\n\n## Key files\n- `CLAUDE.md` — how to build\n"
NOTE = "- A\n  <!--mem id:a-->\n"


@pytest.fixture(params=["cp1252", "cp936"])
def windows(request, monkeypatch):
    """Text files are written with CRLF and read by the system's code page."""
    real = os.fdopen

    def fdopen(fd, mode="r", *a, **k):
        if "b" not in mode and "r" not in mode:
            k.setdefault("newline", "\r\n")
        return real(fd, mode, *a, **k)
    monkeypatch.setattr(os, "fdopen", fdopen)
    monkeypatch.setattr(os, "linesep", "\r\n")
    monkeypatch.setattr(text_io, "_is_windows", lambda: True)
    monkeypatch.setattr(text_io, "_preferred_encoding", lambda: request.param)
    return request.param


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "orbital" / "topics").mkdir(parents=True)
    return str(tmp_path)


def put(ws, rel, raw):
    path = os.path.join(ws, "orbital", *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(raw if isinstance(raw, bytes) else raw.encode("utf-8"))
    return path


def topic(ws, name="releasing", encode=str.encode, note=NOTE):
    """A topic of one note, ``a.md``; the note's path."""
    put(ws, f"topics/{name}/_topic.md", encode(HEAD))
    return put(ws, f"topics/{name}/a.md", encode(note))


def raw_of(path):
    with open(path, "rb") as f:
        return f.read()


def crlf(text):
    return text.replace("\n", "\r\n").encode("utf-8")


def only_crlf(raw):
    return raw.count(b"\n") == raw.count(b"\r\n") > 0


# --- line endings -------------------------------------------------------------

@pytest.mark.parametrize("encode", [str.encode, crlf])
def test_an_index_that_is_current_is_not_written_again(ws, windows, encode):
    path = put(ws, "INDEX.md", encode(INDEX))
    topic(ws, encode=encode)
    topics.refresh_index(ws)
    raw = raw_of(path)
    assert "releasing/_list.md" in raw.decode("utf-8")
    assert topics.refresh_index(ws) is False
    assert raw_of(path) == raw


def test_a_change_of_line_endings_alone_is_no_change(ws, windows):
    paths = [put(ws, "INDEX.md", INDEX), topic(ws), topics.page_path(ws, "releasing"),
             os.path.join(topics.topic_dir(ws, "releasing"), "_topic.md")]
    topics.reconcile(ws)
    raw = [crlf(raw_of(p).decode("utf-8")) for p in paths]
    for p, saved in zip(paths, raw):                             # an editor saved it
        with open(p, "wb") as f:
            f.write(saved)
    assert all(map(only_crlf, raw))
    topics.reconcile(ws)
    assert [raw_of(p) for p in paths] == raw


def test_a_new_file_gets_lf_and_an_old_one_keeps_what_it_has(ws, windows):
    old = topic(ws, encode=lambda t: codecs.BOM_UTF8 + crlf(t))
    for name in ("releasing", topics.TRAY):
        topics.add_notes(ws, name, [topics.make_note(f"New on {name}")])
    topics.refresh_index(ws)
    folder = topics.topic_dir(ws, "releasing")
    made = [os.path.join(folder, "new-on-releasing.md"), os.path.join(folder, "_list.md"),
            topics.page_path(ws, topics.TRAY), topics.index_path(ws)]
    assert all(raw_of(p) and b"\r" not in raw_of(p) for p in made)
    b = next(b for b in topics.read_page(ws, "releasing").notes if b.id == "a")
    topics.change_note(ws, "releasing", b, topics.set_labels(b.lines, {"before": "tagging"}))
    raw = raw_of(old)
    assert b"before:tagging" in raw and only_crlf(raw)
    assert raw.startswith(codecs.BOM_UTF8 + b"- A\r\n") and raw.count(codecs.BOM_UTF8) == 1
    assert topics.read_page(ws, "releasing").when == "Releasing a version"


@pytest.mark.parametrize("encode", [str.encode, crlf])
def test_an_undone_change_leaves_the_exact_bytes(ws, windows, encode):
    topic(ws, encode=encode)
    topics.reconcile(ws)
    folder = topics.topic_dir(ws, "releasing")
    was = {n: raw_of(os.path.join(folder, n)) for n in os.listdir(folder)}
    with topics.journal() as did:
        topics.add_notes(ws, "releasing", [topics.make_note("C")])
        topics.drop_notes(ws, "releasing", topics.read_page(ws, "releasing").notes)
        topics.add_notes(ws, "new", [topics.make_note("D")], title="New")
    assert topics.topic_names(ws) == ["new"]
    for path in dict.fromkeys(p for p, _was, _now in did.steps):
        topic_tidy._undo_file(path, [(a, z) for p, a, z in did.steps if p == path])
    assert {n: raw_of(os.path.join(folder, n)) for n in os.listdir(folder)} == was
    assert topics.topic_names(ws) == ["releasing"]


# --- bytes that are not UTF-8 -------------------------------------------------

@pytest.mark.parametrize("tail", [b"\n- caf\xe9 \xff\n", "\n- 中文说明\n".encode("gbk")])
def test_a_note_file_that_is_not_utf8_is_shown_and_never_rewritten(ws, windows, tail):
    path = topic(ws)
    raw = NOTE.encode() + tail
    put(ws, "topics/releasing/a.md", raw)
    topics.reconcile(ws)
    with pytest.raises(topics.ReadOnly):
        topics.drop_notes(ws, "releasing", topics.read_page(ws, "releasing").notes)
    assert raw_of(path) == raw
    assert "- A → `a.md`" in raw_of(topics.page_path(ws, "releasing")).decode("utf-8")


@pytest.mark.parametrize("head", [HEAD.replace("Releasing", "发布").encode("gbk"), "Before tagging\n".encode("utf-16")])
def test_a_topic_file_that_is_not_utf8_is_left_alone_and_its_notes_are_listed(ws, windows, head):
    topic(ws)
    path = put(ws, "topics/releasing/_topic.md", head)
    topics.reconcile(ws)
    with pytest.raises(topics.ReadOnly):
        topics.add_notes(ws, "releasing", [topics.make_note("Two")])
    assert raw_of(path) == head
    assert b"releasing/_list.md" in raw_of(topics.index_path(ws))
    assert "- A → `a.md`" in raw_of(topics.page_path(ws, "releasing")).decode("utf-8")


@pytest.mark.parametrize("raw", ["# 索引\n- `a/` — 中文\n".encode("gbk"), INDEX.encode("utf-16")])
def test_an_index_that_is_not_utf8_is_left_alone(ws, windows, raw):
    path = put(ws, "INDEX.md", raw)
    topic(ws)
    topics.reconcile(ws)
    assert raw_of(path) == raw
    assert any("topics/releasing/_list.md" in ln for ln in topic_views.index_lines(ws))


def test_text_with_a_replacement_character_in_it_is_still_utf8(ws, windows):
    topic(ws, note="- broken \ufffd before\n  <!--mem id:a-->\n")
    assert topics.retire(ws, "a")


def test_an_undo_does_not_rewrite_what_someone_added_in_another_encoding(ws, windows):
    path = topic(ws)
    with topics.journal() as did:
        b = topics.read_page(ws, "releasing").notes[0]
        topics.change_note(ws, "releasing", b, topics.set_labels(b.lines, {"before": "tagging"}))
    with open(path, "ab") as f:
        f.write("- 中文\n".encode("gbk"))
    raw = raw_of(path)
    with pytest.raises(topics.ReadOnly):
        topic_tidy._undo_file(path, [(a, z) for p, a, z in did.steps if p == path])
    assert raw_of(path) == raw


# --- paths --------------------------------------------------------------------

def test_an_imported_note_names_its_file_from_the_home_folder(monkeypatch):
    monkeypatch.setattr(os, "sep", "\\")
    monkeypatch.setattr(os.path, "expanduser", lambda p: "C:\\Users\\me")
    assert topic_import._source("C:/Users/me/.claude/projects/x/memory\\n.md") == "~/.claude/projects/x/memory/n.md"
    assert topic_import._source("C:\\Users\\me\\n.md") == "~/n.md"
    assert topic_import._source("C:\\Users\\mean\\n.md") == "C:/Users/mean/n.md"


def test_every_path_an_agent_is_shown_has_one_kind_of_separator(tmp_path, monkeypatch):
    ws = str(tmp_path / "Users\\me")
    os.makedirs(ws)
    put(ws, "INDEX.md", INDEX + "- `orbital/skills/x/SKILL.md` — a skill\n")
    topic(ws)
    put(ws, "DECISIONS.md", "# Decisions\n\n- Kites are blue.\n")
    put(ws, "PROJECT_STATE.md", "# State\n\n- Shipping. See orbital/topics/releasing/a.md\n")
    put(ws, "instructions/user_directives.md", "- Always say please.\n")
    os.makedirs(os.path.join(ws, ".workbuddy", "memory"))
    with open(os.path.join(ws, ".workbuddy", "memory", "1.md"), "w", encoding="utf-8") as f:
        f.write("- The string is forty metres long.\n")
    with open(os.path.join(ws, "AGENTS.md"), "w", encoding="utf-8") as f:
        f.write("Be kind to kites.\n")
    topics.refresh_index(ws)
    found = agent_notes.find(ws)                     # its own checks need the real separator
    assert found.instructions and found.folders
    monkeypatch.setattr(agent_notes, "find", lambda _ws: found)
    monkeypatch.setattr(os, "sep", "\\")
    text = topic_views.start_text(ws, topic_views.collect(ws, preferences_path=os.path.join(ws, "AGENTS.md")))
    root = ws.replace("\\", "/")
    for rel in ("orbital/INDEX.md", "orbital/topics/releasing/_list.md", "orbital/skills/x/SKILL.md",
                "orbital/DECISIONS.md", "orbital/PROJECT_STATE.md", ".workbuddy/memory", "AGENTS.md",
                "orbital/instructions/user_directives.md"):
        assert f"{root}/{rel}" in text, rel
    assert "\\" not in text


@pytest.mark.skipif(os.sep == "\\", reason="there a backslash is never part of a name")
def test_a_backslash_in_a_folder_name_stays_on_other_systems():
    assert topic_views.absolute("orbital/x.md", "/p/a\\b") == "/p/a\\b/orbital/x.md"
