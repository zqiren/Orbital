"""Topic pages on Windows (agent_os/agent/topics.py and topic_*.py): files
with CRLF, bytes in the system's code page, and paths with ``\\``. Windows is
imitated, so these run and mean the same on every system."""
import codecs
import os

import pytest

from agent_os.agent import agent_notes, topic_import, topic_move, topic_tidy, topic_views, topics
from agent_os.utils import text_io

HEAD = "---\nformat: 1\ntitle: Releasing\nwhen: Releasing a version\n---\n"
INDEX = "# INDEX\n\n## Key files\n- `CLAUDE.md` — how to build\n"
PAGE = HEAD + "\n- A\n  <!--mem id:a-->\n- B\n  <!--mem id:b-->\n"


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
    put(ws, "topics/releasing.md", encode(PAGE))
    topics.refresh_index(ws)
    raw = raw_of(path)
    assert "releasing.md" in raw.decode("utf-8")
    assert topics.refresh_index(ws) is False
    assert raw_of(path) == raw


def test_a_change_of_line_endings_alone_is_no_change(ws, windows):
    path = put(ws, "INDEX.md", INDEX)
    page = put(ws, "topics/releasing.md", PAGE)
    topics.refresh_index(ws)
    put(ws, "INDEX.md", crlf(raw_of(path).decode("utf-8")))      # an editor saved it
    put(ws, "topics/releasing.md", crlf(PAGE))
    raw = raw_of(path)
    assert topics.refresh_index(ws) is False
    topics.reconcile(ws)
    assert raw_of(path) == raw and raw_of(page) == crlf(PAGE)


def test_a_new_file_gets_lf_and_an_old_one_keeps_what_it_has(ws, windows):
    one = put(ws, "topics/one.md", PAGE)
    two = put(ws, "topics/two.md", codecs.BOM_UTF8 + crlf(PAGE.replace("id:", "id:x")))
    for name in ("one", "two", topics.TRAY):
        topics.add_notes(ws, name, [topics.make_note(f"New on {name}")])
    topics.refresh_index(ws)
    assert b"\r" not in raw_of(one) + raw_of(topics.page_path(ws, topics.TRAY)) + raw_of(topics.index_path(ws))
    assert only_crlf(raw_of(two)) and raw_of(two).startswith(codecs.BOM_UTF8 + b"---\r\n")
    assert raw_of(two).count(codecs.BOM_UTF8) == 1
    assert [b.text for b in topics.read_page(ws, "two").notes] == ["New on two", "A", "B"]


@pytest.mark.parametrize("encode", [str.encode, crlf])
def test_an_undone_change_leaves_the_exact_bytes(ws, windows, encode):
    path = put(ws, "topics/releasing.md", encode(PAGE))
    with pytest.raises(topic_move.MoveFailed):
        with topic_tidy.guarded(ws):
            topics.add_notes(ws, "releasing", [topics.make_note("C")])
            raise topic_move.MoveFailed("stop")
    assert raw_of(path) == encode(PAGE)


# --- bytes that are not UTF-8 -------------------------------------------------

@pytest.mark.parametrize("tail", [b"\n- caf\xe9 \xff\n", "\n- 中文说明\n".encode("gbk")])
def test_a_page_that_is_not_utf8_is_shown_and_never_rewritten(ws, windows, tail):
    raw = PAGE.encode() + tail
    path = put(ws, "topics/releasing.md", raw)
    topics.reconcile(ws)
    with pytest.raises(topics.ReadOnly):
        topics.add_notes(ws, "releasing", [topics.make_note("Two")])
    assert raw_of(path) == raw
    assert b"releasing.md" in raw_of(topics.index_path(ws))
    assert "A" in [b.text for b in topics.read_page(ws, "releasing").notes]


@pytest.mark.parametrize("raw", ["# 索引\n- `a/` — 中文\n".encode("gbk"), INDEX.encode("utf-16")])
def test_an_index_that_is_not_utf8_is_left_alone(ws, windows, raw):
    path = put(ws, "INDEX.md", raw)
    put(ws, "topics/releasing.md", PAGE)
    topics.reconcile(ws)
    assert raw_of(path) == raw
    assert any("topics/releasing.md" in ln for ln in topic_views.index_lines(ws))


def test_text_with_a_replacement_character_in_it_is_still_utf8(ws, windows):
    put(ws, "topics/releasing.md", PAGE + "- broken \ufffd before\n")
    assert topics.add_notes(ws, "releasing", [topics.make_note("Two")])


def test_an_undo_does_not_rewrite_what_someone_added_in_another_encoding(ws, windows):
    path = put(ws, "topics/releasing.md", PAGE)
    with pytest.raises(topic_move.MoveFailed):
        with topic_tidy.guarded(ws):
            topics.add_notes(ws, "releasing", [topics.make_note("C")])
            with open(path, "ab") as f:
                f.write("- 中文\n".encode("gbk"))
            raw = raw_of(path)
            raise topic_move.MoveFailed("stop")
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
    put(ws, "topics/releasing.md", PAGE)
    put(ws, "DECISIONS.md", "# Decisions\n\n- Kites are blue.\n")
    put(ws, "PROJECT_STATE.md", "# State\n\n- Shipping. See orbital/topics/releasing.md\n")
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
    for rel in ("orbital/INDEX.md", "orbital/topics/releasing.md", "orbital/skills/x/SKILL.md",
                "orbital/DECISIONS.md", "orbital/PROJECT_STATE.md", ".workbuddy/memory", "AGENTS.md",
                "orbital/instructions/user_directives.md"):
        assert f"{root}/{rel}" in text, rel
    assert "\\" not in text


@pytest.mark.skipif(os.sep == "\\", reason="there a backslash is never part of a name")
def test_a_backslash_in_a_folder_name_stays_on_other_systems():
    assert topic_views.absolute("orbital/x.md", "/p/a\\b") == "/p/a\\b/orbital/x.md"
