# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Notes other agents keep for a project: found by the daemon, given one line
each, and shown to a pinned worker (once, in its first message) and to
Orbital's own agent (frozen for the run).
"""

from __future__ import annotations

import json
import os
import sys
from unittest.mock import AsyncMock

import pytest

from agent_os.agent import agent_notes as an
from agent_os.agent import memory_entries, record_reply
from agent_os.agent.session import Session
from agent_os.agent.sub_agent_prompt import (
    START_MEMORY_FOOTER, START_MEMORY_HEADER, start_memory_block,
)
from agent_os.daemon_v2.record_fork import ForkOutcome
from tests.unit.test_record_fork_224 import HANDLE, _rig
from tests.unit.test_record_reply_1224 import _form, _turn
from tests.unit.test_worker_start_memory_dispatch import (  # noqa: F401 — env is a fixture
    _adapter, _manager, _send, env, old_files,
)

WB = ".workbuddy/memory"


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "ws" / "orbital").mkdir(parents=True)
    return str(tmp_path / "ws")


@pytest.fixture
def by_record(monkeypatch):
    monkeypatch.setattr(an, "SHOW", an.SHOW_RECORD_LINES)


@pytest.fixture
def per_note(monkeypatch):
    monkeypatch.setattr(an, "SHOW", an.SHOW_EXCERPTS)


def _put(ws, rel, text="- a fact about kites and strings and wind\n", at=1000):
    path = os.path.join(ws, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.utime(path, (at, at))
    return path


def _claude(tmp_path, ws, **files):
    """Claude Code's own project folder for ``ws``, with these notes."""
    root = tmp_path / "home" / ".claude" / "projects" / "-x-ws"
    (root / "memory").mkdir(parents=True)
    (root / "s.jsonl").write_text(json.dumps({"type": "user", "cwd": ws}) + "\n", encoding="utf-8")
    for name, text in files.items():
        _put(str(root), f"memory/{name}.md", text)
    return str(root / "memory").replace("\\", "/")


def _state(ws):
    with open(os.path.join(ws, "orbital", an.FILE_NAME), encoding="utf-8") as fh:
        return json.load(fh)


# --- finding --------------------------------------------------------------------


def test_only_md_files_directly_in_a_memory_folder_at_the_root_or_in_a_dot_folder(ws):
    for rel in ("memory/a.md", f"{WB}/b.md", ".claude/memory/c.md"):
        _put(ws, rel)
    for rel in ("orbital/memory/no.md", "orbital/no.md", f"{WB}/deeper/no.md", f"{WB}/no.txt",
                "src/memory/no.md", ".workbuddy/x/memory/no.md", ".workbuddy/no.md"):
        _put(ws, rel)
    _put(ws, f"{WB}/empty.md", "")
    found = an.find(ws)
    assert [(n.path, n.agent) for n in found.notes] == [
        (".claude/memory/c.md", "Claude Code"), (f"{WB}/b.md", "WorkBuddy"),
        ("memory/a.md", "memory")]


def test_the_newest_are_looked_at_and_big_files_are_only_counted(ws, monkeypatch):
    monkeypatch.setattr(an, "MAX_NOTES_PER_FOLDER", 2)
    monkeypatch.setattr(an, "MAX_NOTE_BYTES", 100)
    for i in range(4):
        _put(ws, f"{WB}/{i}.md", at=1000 + i)
    _put(ws, f"{WB}/big.md", "x" * 101, at=9000)
    folder, = an.find(ws).folders
    assert [n.path for n in folder.notes] == [f"{WB}/3.md", f"{WB}/2.md"]
    assert folder.total == 5


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need rights on Windows")
def test_a_link_out_of_the_project_or_into_orbital_is_not_followed(ws, tmp_path):
    outside = _put(str(tmp_path), "elsewhere/memory/secret.md")
    _put(ws, "orbital/memory/own.md")
    os.makedirs(os.path.join(ws, ".a"))
    os.symlink(os.path.dirname(outside), os.path.join(ws, ".a", "memory"))
    os.makedirs(os.path.join(ws, ".b"))
    os.symlink(os.path.join(ws, "orbital", "memory"), os.path.join(ws, ".b", "memory"))
    _put(ws, f"{WB}/in.md")
    os.symlink(outside, os.path.join(ws, *WB.split("/"), "out.md"))
    os.symlink(outside, os.path.join(ws, "CLAUDE.md"))
    found = an.find(ws)
    assert [n.path for n in found.notes] == [f"{WB}/in.md"] and not found.instructions


def test_claude_codes_folder_outside_the_project(ws, tmp_path):
    mem = _claude(tmp_path, ws, tone="---\ndescription: Short answers.\n---\nx\n",
                  MEMORY="- [Tone](tone.md)\n")
    folder, = an.find(ws).folders
    assert [n.path for n in folder.notes] == [f"{mem}/tone.md"]
    assert folder.index == f"{mem}/MEMORY.md" and folder.total == 1


def test_instruction_files_have_a_fixed_line_and_orbitals_own_agents_md_is_not_one(ws):
    from agent_os.daemon_v2.agent_md_seeder import AGENT_MD_TEMPLATE
    _put(ws, "CLAUDE.md", "x")
    _put(ws, "AGENTS.md", AGENT_MD_TEMPLATE)
    os.makedirs(os.path.join(ws, ".cursor", "rules"))
    assert [n.path for n in an.find(ws).instructions] == ["CLAUDE.md", ".cursor/rules"]
    _put(ws, "AGENTS.md", "# Mine\n")
    assert "AGENTS.md" in [n.path for n in an.find(ws).instructions]
    assert "CLAUDE.md — Claude Code's own instructions for this project\n" in an.section(ws)


# --- the line without a model -----------------------------------------------------


@pytest.mark.parametrize("text, name, line", [
    # A dated daily file.
    ("# 2026-11-04\n\n- 用户要把「氛围桌面工作台」生产化：生图节点 → GLM 规划首尾转场\n- b\n",
     "2026-11-04.md", "用户要把「氛围桌面工作台」生产化：生图节点 → GLM 规划首尾转场"),
    ("# Nov 4, 2026 (Wed)\n## 10:30\n* [ ] Port **4200** is the `ambient-studio` tool's own port\n",
     "x.md", "Port 4200 is the ambient-studio tool's own port"),
    ("# 2026年11月4日 星期三\n1. 端口 4200 是本地工具，旧原型在 4190，两者可以同时运行\n", "x.md",
     "端口 4200 是本地工具，旧原型在 4190，两者可以同时运行"),
    # Very short first line: the next one joins it.
    ("# Kling API\n\n- first/last frame takes 3 to 30 seconds\n- c\n", "a.md",
     "Kling API: first/last frame takes 3 to 30 seconds"),
    ("- shipped v2\n- moved the server to port 9\n", "a.md",
     "shipped v2; moved the server to port 9"),
    # Headings only.
    ("# 2026-11-04\n## Deploy steps\n### Rollback\n", "a.md", "Deploy steps: Rollback"),
    # The title is the file's name, or all there is.
    ("# Kling notes\n\nUses the v4 endpoint of the video service, never v3.\n", "kling-notes.md",
     "Uses the v4 endpoint of the video service, never v3."),
    ("# Kling notes\n", "a.md", "Kling notes"),
    ("# 2026-11-04\n", "2026-11-04.md", ""),
    ("", "a.md", ""), ("\n---\n***\n", "a.md", ""),
    # Frontmatter, comments and links are not what it says.
    ("---\nname: a\n---\n<!-- made by\na tool -->\nSee [the long design document](docs/d.md) for the node model\n",
     "a.md", "See the long design document for the node model"),
])
def test_an_excerpt_is_the_first_line_that_says_something(text, name, line):
    assert an.excerpt(text, name) == line


def test_a_long_line_is_cut_at_a_word_or_a_character():
    cut = an.excerpt("- " + "alpha beta " * 40)
    assert len(cut) <= an.LINE_CHARS and cut.endswith(("alpha…", "beta…"))
    cut = an.excerpt("- " + "风筝在天上飞" * 60)
    assert len(cut) == an.LINE_CHARS and cut.endswith("…")


def test_a_notes_own_description_wins(ws):
    _put(ws, f"{WB}/a.md", "---\ndescription: |\n  Kling\n  parameters\n---\n- something else\n")
    an.section(ws)
    kept = _state(ws)["notes"][f"{WB}/a.md"]
    assert (kept["line"], kept["from"]) == ("Kling parameters", "description")


# --- the kept lines -----------------------------------------------------------------


def test_the_file_is_a_cache_that_follows_the_notes(ws):
    path = _put(ws, f"{WB}/a.md", "- the first thing this note says about kites\n")
    assert "the first thing" in an.section(ws)
    assert _state(ws)["notes"][f"{WB}/a.md"]["from"] == "excerpt"
    assert os.listdir(os.path.join(ws, "orbital")) == [an.FILE_NAME]      # no temp file left
    with open(os.path.join(ws, "orbital", an.FILE_NAME), "w", encoding="utf-8") as fh:
        fh.write("{broken")
    assert an.load(ws) == {} and "the first thing" in an.section(ws)
    _put(ws, f"{WB}/a.md", "- another thing altogether, about strings\n", at=2000)
    assert "another thing" in an.section(ws)
    os.unlink(path)
    _put(ws, f"{WB}/b.md")
    an.section(ws)
    assert list(_state(ws)["notes"]) == [f"{WB}/b.md"]


@pytest.mark.parametrize("data", [
    "[]", '{"notes": 3}', '{"notes": {".workbuddy/memory/a.md": 1}}',
    '{"notes": {".workbuddy/memory/a.md": {"line": 5, "asked": 7}}}'])
def test_a_file_of_another_shape_does_no_harm(ws, data, by_record):
    _put(ws, f"{WB}/a.md")
    with open(os.path.join(ws, "orbital", an.FILE_NAME), "w", encoding="utf-8") as fh:
        fh.write(data)
    assert "1 more in" in an.section(ws)
    assert [o.note.path for o in an.offer(ws)] == [f"{WB}/a.md"]


def test_nothing_is_written_into_a_project_not_in_use(tmp_path):
    _put(str(tmp_path / "ws"), f"{WB}/a.md")
    assert "kites" in an.section(str(tmp_path / "ws"))
    assert not (tmp_path / "ws" / "orbital").exists()


# --- the section ----------------------------------------------------------------------


def test_a_folder_is_one_entry_whose_notes_how_many_and_what_the_newest_say(ws, tmp_path):
    for d in range(1, 21):
        _put(ws, f"{WB}/2026-11-{d:02d}.md", f"# 2026-11-{d:02d}\n- on day {d} we settled the kite's string length\n")
    _put(ws, f"{WB}/2026-11-21.md", "# 2026-11-21\n")           # says nothing: the next one is quoted
    mem = _claude(tmp_path, ws, MEMORY="- x\n", tone="---\ndescription: Short answers.\n---\nx\n")
    _put(ws, "CLAUDE.md", "x")
    first = an.section(ws)
    assert first.split("\n") == [
        an.FOLDERS_HEADING.format(workspace=ws),
        "CLAUDE.md — Claude Code's own instructions for this project",
        f"{WB}/ — WorkBuddy's notes, 21 files, 2026-11-01–2026-11-21",
        *(f"  - on day {d} we settled the kite's string length" for d in (20, 19, 18)),
        f"{mem}/ — Claude Code's notes, 1 file, 1970-01-01",
        "  - Short answers.",
        f"  index: {mem}/MEMORY.md",
        an.FOLDERS_CLOSING]
    # Only what is quoted was read, and the text is the same from a cold cache.
    assert len(_state(ws)["notes"]) == 4
    os.unlink(os.path.join(ws, "orbital", an.FILE_NAME))
    assert an.section(ws).encode() == first.encode() == an.section(ws).encode()
    os.unlink(os.path.join(ws, ".workbuddy", "memory", "2026-11-20.md"))
    assert "day 17" in an.section(ws)


def test_the_closing_line_sends_the_agent_to_the_whole_folder(ws):
    """Not only to the subjects of the few notes that are quoted."""
    _put(ws, f"{WB}/a.md")
    assert an.section(ws).split("\n")[-1] == (
        "Only the newest notes are quoted above; the older ones are in the same folder. "
        "Before work that may have been done or decided before, search the whole folder for "
        "a keyword (grep -ri <keyword> <folder>) and read the files that match.")


def test_the_root_memory_folder_is_nobodys(ws):
    _put(ws, "memory/a.md")
    assert "\nmemory/ — notes, 1 file, " in an.section(ws)


@pytest.mark.parametrize("line", ["word " * 60, "风筝在天上飞" * 60])
@pytest.mark.parametrize("folders, notes", [(1, 1), (1, 300), (3, 4), (60, 2)])
def test_the_section_never_outgrows_its_cap(ws, line, folders, notes):
    for name in ("CLAUDE.md", "AGENTS.md", ".cursor/rules"):
        _put(ws, name, "mine")
    for f in range(folders):
        for n in range(notes):
            _put(ws, f".agent{f:02d}/memory/{n}.md", f"- {line}\n")
    text = an.section(ws)
    assert memory_entries.est_tokens(text) <= an.SECTION_TOKENS
    assert text.endswith(an.FOLDERS_CLOSING) and text.count("  - ") >= min(notes, 3)
    found = an.find(ws)
    entry = an._folder_entry(found.folders[0], an.load(ws))
    assert memory_entries.est_tokens("\n".join(entry)) <= an.FOLDER_TOKENS
    assert len(entry) == 1 + min(notes, 3)
    listed = text.count("/memory/ — ")
    if folders == 60:
        assert f"\n{60 - listed} more folders of notes ({2 * (60 - listed)} files)" in text
    assert listed >= min(folders, 2)


def test_a_project_path_too_long_for_the_cap_gives_no_section():
    found = an.Found([an.Note("CLAUDE.md", "/x", "claude", fixed="x")])
    assert an.render("/" + "山" * 900, found, {}) == ""


def test_the_day_in_the_name_decides_what_is_newest(ws):
    """A cloned project's files all have the time of the clone."""
    _put(ws, f"{WB}/2026-11-05.md", at=10 ** 9 + 5)
    _put(ws, f"{WB}/log_20261211.md", at=10 ** 9)
    _put(ws, f"{WB}/2026-13-45.md", at=10 ** 9)              # not a date
    folder, = an.find(ws).folders
    assert [os.path.basename(n.path) for n in folder.notes] == [
        "log_20261211.md", "2026-11-05.md", "2026-13-45.md"]


# --- the section with a line per note (switched off) ----------------------------------


def test_newest_first_with_a_tie_break_and_the_same_bytes_every_time(ws, per_note):
    for name, at in (("b", 5), ("a", 5), ("c", 9)):
        _put(ws, f"{WB}/{name}.md", f"- note {name} says something about flying kites\n", at=at)
    first = an.section(ws)
    assert first.split("\n") == [an.NOTES_HEADING.format(workspace=ws)] + [
        f"{WB}/{n}.md — note {n} says something about flying kites" for n in "cab"]
    os.unlink(os.path.join(ws, "orbital", an.FILE_NAME))
    assert an.section(ws).encode() == first.encode() == an.section(ws).encode()


@pytest.mark.parametrize("show", [an.SHOW_FOLDERS, an.SHOW_EXCERPTS])
def test_an_agent_is_not_shown_its_own_notes(ws, tmp_path, monkeypatch, show):
    monkeypatch.setattr(an, "SHOW", show)
    _claude(tmp_path, ws, tone="---\ndescription: Short answers.\n---\nx\n")
    _put(ws, "CLAUDE.md", "x")
    _put(ws, ".codex/memory/z.md")
    for own, others in (("claude-code", ".codex/memory"), ("codex", "Short answers.")):
        text = an.section(ws, own)
        assert others in text
        assert ("Short answers." in text) == ("CLAUDE.md" in text) == (own != "claude-code")
    assert "Short answers." in an.section(ws) and ".codex/memory" in an.section(ws)
    os.unlink(os.path.join(ws, ".codex", "memory", "z.md"))
    assert an.section(ws, "claude-code") == ""


def test_what_has_no_room_or_no_line_is_counted_not_named(ws, tmp_path, per_note):
    mem = _claude(tmp_path, ws, MEMORY="- x\n", **{
        f"n{i:02d}": f"---\ndescription: {'word ' * 30}{i}\n---\n" for i in range(60)})
    _put(ws, f"{WB}/2026-11-04.md", "# 2026-11-04\n", at=10 ** 9)
    text = an.section(ws)
    lines = text.split("\n")
    shown = sum(ln.startswith(mem) for ln in lines)
    assert 5 < shown < 60 and memory_entries.est_tokens(text) < an.NOTE_LINES_TOKENS + 100
    assert lines[-1] == (f"1 more in {WB}/; {60 - shown} more in {mem}/ (index: {mem}/MEMORY.md)")
    assert "2026-11-04" not in text


def test_the_start_block_puts_what_changes_least_first(ws, monkeypatch):
    for name in ("PROJECT_STATE", "DECISIONS", "LESSONS"):
        _put(ws, f"orbital/{name}.md", f"- {name} line\n")
    before = start_memory_block(ws, "claude-code")
    _put(ws, f"{WB}/a.md")
    block = start_memory_block(ws, "claude-code")
    # The section is an addition: the rest is the same text.
    section = an.section(ws, "claude-code")
    assert block == before.replace(START_MEMORY_HEADER, f"{START_MEMORY_HEADER}\n\n{section}")
    order = [block.index(s) for s in
             (f"{WB}/", "LESSONS line", "DECISIONS line", "PROJECT_STATE line",
              START_MEMORY_FOOTER)]
    assert order == sorted(order)
    monkeypatch.setattr(an, "find", lambda ws: 1 / 0)
    assert start_memory_block(ws, "claude-code") == before


async def test_a_pinned_worker_gets_the_lines_once_and_a_dispatched_one_never(env, old_files):
    _put(env.ws, f"{WB}/a.md")
    mgr, adapter = _manager(env), _adapter()
    assert await _send(mgr, adapter, "brief", initiator="management_agent") == "brief"
    assert f"{WB}/ — WorkBuddy's notes, 1 file" in await _send(mgr, adapter, "one")
    _put(env.ws, f"{WB}/b.md", at=5000)
    assert await _send(mgr, adapter, "two") == "two"


async def test_the_receivers_own_notes_stay_out_of_its_first_message(env):
    _put(env.ws, ".codex/memory/a.md")
    assert ".codex/memory" not in await _send(_manager(env), _adapter(), "one")


# --- Orbital's own agent --------------------------------------------------------------


def test_the_built_in_agent_gets_one_row_frozen_for_the_run(ws):
    from agent_os.agent.context import ContextManager
    from agent_os.agent.workspace_files import WorkspaceFileManager
    from tests.unit.test_context_prune_cache_stability import _Builder, _ctx

    def make():
        return ContextManager(Session.new("s", ws), _Builder(), _ctx(ws),
                              model_context_limit=200_000,
                              workspace_files=WorkspaceFileManager(ws))
    cm = make()
    _put(ws, "orbital/DECISIONS.md", "- Kites are blue\n")
    plain = [m["content"] for m in cm.prepare() if m["role"] == "system"]
    _put(ws, f"{WB}/a.md")
    assert [m["content"] for m in cm.prepare() if m["role"] == "system"] == plain
    cm.begin_run()
    rows = [m["content"] for m in cm.prepare() if m["role"] == "system"]
    assert rows == [*plain[:2], an.section(ws), *plain[2:]]
    _put(ws, f"{WB}/b.md", at=9000)
    assert [m["content"] for m in cm.prepare() if m["role"] == "system"] == rows
    # The Memory session starts from the same rows.
    other = make()
    other.adopt_layer1_snapshot(cm.layer1_snapshot())
    other.begin_run()
    assert [m["content"] for m in other.prepare() if m["role"] == "system"] == rows


# --- the line from the record -----------------------------------------------------------


async def test_by_default_no_note_text_enters_a_record(tmp_path, monkeypatch):
    assert an.SHOW == an.SHOW_FOLDERS
    texts = []
    for i, notes in enumerate((False, True)):
        mgr, sub, session, ws, _store = _rig(tmp_path / str(i))
        if notes:
            _put(str(ws), f"{WB}/a.md")
        sub.run_record_fork = AsyncMock(return_value=ForkOutcome(True, "", "nothing to record"))
        await _turn(mgr, session, tmp_path / str(i))
        texts.append(sub.run_record_fork.call_args.args[3])
    assert texts[0] == texts[1]
    assert "reply exactly: nothing to record\n" in texts[0] and "<note" not in texts[0]


def test_the_record_carries_the_newest_notes_within_its_caps(ws, by_record, monkeypatch):
    monkeypatch.setattr(an, "RECORD_NOTE_CHARS", 100)
    monkeypatch.setattr(an, "RECORD_NOTES_CHARS", 250)
    for i in range(6):
        _put(ws, f"{WB}/{i}.md", f"line one of {i}\n" + "word " * 14 + "\n" + "z" * 90 + "\n", at=i + 1)
    _put(ws, f"{WB}/own.md", "---\ndescription: has one\n---\n", at=99)
    offered = an.offer(ws)
    assert [o.note.path for o in offered] == [f"{WB}/5.md", f"{WB}/4.md"]
    assert offered[0].text.endswith("word\n(cut here)")
    monkeypatch.setattr(an, "NOTES_PER_RECORD", 1)
    assert len(an.offer(ws)) == 1
    text = record_reply.build_text(ws, [], notes=offered)
    assert f"--- note {WB}/5.md (by WorkBuddy) ---\nline one of 5\n" in text
    assert "give only the note blocks" in text and "reply exactly: nothing" not in text
    # Without them the message is what it was.
    plain = record_reply.build_text(ws, [])
    assert "note" not in plain.split("Reply with only this form")[1].split("nothing to record")[0]


def test_a_windows_spelling_of_an_offered_note_is_that_note(monkeypatch):
    import ntpath
    monkeypatch.setattr(record_reply, "_PATH", ntpath)
    ws = "C:\\Users\\Pat O'Brien\\ws"
    outside = "C:/Users/Pat O'Brien/.claude/projects/C--ws/memory/a.md"
    offered = [an.Offer(an.Note(p, p, "x"), "text") for p in (f"{WB}/a.md", outside)]

    def got(path):
        return record_reply.parse(ws, f'<orbit-record><note path="{path}">x</note></orbit-record>',
                                  notes=offered).notes
    win = f"{WB}/a.md".replace("/", "\\")
    for path in (f"{WB}/a.md", win, ".\\" + win, f"{ws}\\{win}", f"c:/users/pat o'brien/ws/{WB}/a.md",
                 f"/c/Users/Pat O'Brien/ws/{WB}/a.md"):
        assert got(path) == {f"{WB}/a.md": "x"}, path
    for path in (outside, outside.replace("/", "\\"), "c" + outside[1:], "/c" + outside[2:]):
        assert got(path) == {outside: "x"}, path
    for path in (f"{WB}/b.md", f"..\\{win}", f"D:/ws/{WB}/a.md"):
        assert got(path) == {}, path


def test_only_offered_paths_and_short_lines_are_taken(ws, by_record):
    for n in "abc":
        _put(ws, f"{WB}/{n}.md")
    offered = an.offer(ws)
    record = record_reply.parse(ws, (
        "<orbit-record>\n"
        f'<note path="{WB}/a.md">\n- Kling 4.0,\n  port 4200\n</note>\n'
        f'<note path="{ws}/{WB}/b.md">{"x" * 301}</note>\n'
        f"<note path='{WB}/c.md'> </note>\n"
        '<note path="../../etc/passwd">no</note>\n'
        "</orbit-record>"), notes=offered)
    assert record.notes == {f"{WB}/a.md": "Kling 4.0, port 4200"} and not record.blocks
    assert [s.split(": ")[-1] for s in record.skipped] == [
        "301 characters is too long for a line", "empty", "not a note the message offered"]
    # Notes alone, even refused ones, never cost a second call.
    again = record_reply.ask_again(ws, notes=offered)
    assert again('<orbit-record><note path="x">y</note></orbit-record>') is None
    assert again("I did it.") == record_reply.AGAIN


async def test_a_line_from_the_record_is_kept_until_the_note_changes(tmp_path, by_record, caplog):
    caplog.set_level("INFO")
    mgr, sub, session, ws, _store = _rig(tmp_path)
    ws = str(ws)
    _put(ws, f"{WB}/a.md")
    _put(ws, f"{WB}/b.md")
    assert f"2 more in {WB}/" in an.section(ws) and "a.md" not in an.section(ws)
    sub.run_record_fork = AsyncMock(return_value=ForkOutcome(True, "", _form(
        ("add", "orbital/PROJECT_STATE.md", "- The kite flies")).replace(
            "</orbit-record>", f'<note path="{WB}/a.md">why kites fly</note></orbit-record>')))
    await _turn(mgr, session, tmp_path)
    sub.run_record_fork.assert_awaited_once()
    with open(os.path.join(ws, "orbital", "PROJECT_STATE.md"), encoding="utf-8") as fh:
        assert "The kite flies" in fh.read()
    assert "1 of 2 notes got a line" in caplog.text
    kept = _state(ws)["notes"][f"{WB}/a.md"]
    assert (kept["line"], kept["from"]) == ("why kites fly", HANDLE)
    assert f"{WB}/a.md — why kites fly\n1 more in" in an.section(ws)
    # b was passed over once: one more offer, then not until it changes.
    offered = an.offer(ws)
    assert [o.note.path for o in offered] == [f"{WB}/b.md"]
    an.keep_lines(ws, offered, {}, HANDLE)
    assert an.offer(ws) == []
    _put(ws, f"{WB}/a.md", "- new text\n", at=7000)
    _put(ws, f"{WB}/b.md", "- new text\n", at=7001)
    assert [o.note.path for o in an.offer(ws)] == [f"{WB}/b.md", f"{WB}/a.md"]
    assert "why kites fly" in an.section(ws)          # the old line stands meanwhile


def test_an_excerpt_is_replaced_once_the_record_makes_the_lines(ws, monkeypatch):
    _put(ws, f"{WB}/a.md")
    an.section(ws)
    monkeypatch.setattr(an, "SHOW", an.SHOW_RECORD_LINES)
    assert "a fact about kites" in an.section(ws)
    offered = an.offer(ws)
    an.keep_lines(ws, offered, {f"{WB}/a.md": "kite facts"}, "codex")
    assert f"{WB}/a.md — kite facts" in an.section(ws) and an.offer(ws) == []
