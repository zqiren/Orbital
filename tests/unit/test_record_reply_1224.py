# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A pinned agent's end-of-turn record in one model call: the agent writes it
in its reply (``agent/record_reply.py``), Orbital applies it.

Covered: the message, reading the form, applying it through the app's write
rules, one more ask then the file tools, refused tool calls, the count of
calls and tokens, and everything that follows a record (marker, INDEX archive
lines, offered places, goals card, author in the version history, worktrees).
"""

from __future__ import annotations

import ntpath
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from agent_os.agent import memory_editor, record_reply, state_blocks
from agent_os.agent.record_reply import apply, build_text, parse
from agent_os.daemon_v2 import record_fork
from agent_os.daemon_v2.record_fork import ForkOutcome
from tests.unit.test_record_fork_224 import (
    HANDLE, PROJECT, SID, _claude_parent, _codex_parent, _FakeFork, _FakeParent, _rig,
    _user_turn, _wire,
)

STATE = """# State

## Focus
- Building the login page
  <!--mem id:aaaa1111 created:2026-12-01 touched:2026-12-01-->
  detail of the login page
- Tests are red
  <!--mem id:bbbb2222 created:2026-12-01 touched:2026-12-01-->

## Next
- Ship v2
  <!--mem id:cccc3333 created:2026-12-01 touched:2026-12-01-->
"""
DECISIONS = """## Storage
- Use SQLite for the cache
  <!--mem id:dddd4444 created:2026-12-01 touched:2026-12-01-->

## Style
- Tabs are 4 spaces
  <!--mem id:eeee5555 created:2026-12-01 touched:2026-12-01-->
"""


@pytest.fixture
def ws(tmp_path):
    orbital = tmp_path / "ws" / "orbital"
    (orbital / "instructions").mkdir(parents=True)
    (orbital / "PROJECT_STATE.md").write_text(STATE, encoding="utf-8")
    (orbital / "DECISIONS.md").write_text(DECISIONS, encoding="utf-8")
    (orbital / "instructions" / "project_goals.md").write_text("# Goals\n- ship\n", encoding="utf-8")
    return str(tmp_path / "ws")


def _file(ws, rel):
    path = os.path.join(ws, *rel.split("/"))
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _form(*blocks):
    body = "\n".join(f'<{v} path="{p}">\n{t}\n</{v}>' for v, p, t in blocks)
    return f"<orbit-record>\n{body}\n</orbit-record>"


def _apply(ws, reply, **kw):
    record = parse(ws, reply, **kw)
    assert record is not None
    return apply(ws, record, session_id=SID, agent=HANDLE)


def _entries(text):
    return {b.content_lines[0].lstrip("- "): b for b in state_blocks.parse(text)[1]}


S, D, L, I, G = (record_reply.STATE, record_reply.DECISIONS, record_reply.LESSONS,
                 record_reply.INDEX, record_reply.GOALS)


# -- the message ------------------------------------------------------------


def test_the_message_carries_the_state_view_and_the_headings_only(ws):
    text = build_text(ws, ["src/a.py"], boundary="BOUNDARY {x} orbital/")
    assert text.startswith("[Orbital memory] Your last turn is ending.")
    assert "Files this turn changed: src/a.py\nBOUNDARY {x} orbital/\n" in text
    assert "- Building the login page\n  detail of the login page\n- Tests are red" in text
    assert "<!--mem id:" not in text and "<!--format PROJECT_STATE" not in text
    assert "--- headings in orbital/DECISIONS.md ---\n## Storage\n## Style\n" in text
    assert "--- newest entries in orbital/DECISIONS.md (first lines) ---\n- Use SQLite" in text
    assert "This project has no goals yet" not in text
    assert "(in an add block)" in build_text(ws, [], goals_missing=True)


def test_a_worktree_message_names_the_project_folder_but_not_inside_the_memory(ws):
    with open(os.path.join(ws, "orbital", "PROJECT_STATE.md"), "a", encoding="utf-8") as fh:
        fh.write("- See orbital/notes.md\n")
    text = build_text(ws, [], memory_dir=os.path.join(ws, "orbital"))
    # Forward slashes on Windows too: the message is one spelling throughout.
    base = os.path.join(ws, "orbital").replace("\\", "/")
    assert f'<add path="{base}/PROJECT_STATE.md">' in text
    assert f"--- headings in {base}/DECISIONS.md ---" in text
    assert "- See orbital/notes.md" in text                 # the file's own words
    _apply(ws, _form(("add", f"{base}/PROJECT_STATE.md", "## Next\n- From a worktree")))
    assert "- From a worktree" in _file(ws, S)


def test_the_state_goes_in_with_its_detail_where_the_prompt_would_hide_it(ws):
    from agent_os.agent import memory_entries
    entries = "\n".join(f"- Entry {n} " + "word " * 40 + f"\n  detail {n} " + "more " * 60
                        for n in range(18))
    with open(os.path.join(ws, "orbital", "PROJECT_STATE.md"), "w", encoding="utf-8") as fh:
        fh.write("## Now\n" + entries + "\n")
    injected = memory_entries.inject_view(_file(ws, S), "state", 2000)
    assert "detail 0 " not in injected
    text = build_text(ws, [])
    assert all(f"detail {n} " in text for n in range(18))


def test_only_the_newest_decisions_are_quoted(ws):
    with open(os.path.join(ws, "orbital", "DECISIONS.md"), "w", encoding="utf-8") as fh:
        fh.write("## A\n" + "".join(
            f"- Choice {n}\n  <!--mem id:c{n:07d} created:2026-12-{n:02d} touched:2026-12-{n:02d}-->\n"
            for n in range(1, 21)))
    text = build_text(ws, [])
    assert "- Choice 14\n" not in text and "- Choice 15\n- Choice 16\n" in text


# -- reading the form -------------------------------------------------------


@pytest.mark.parametrize("reply", ["nothing to record", "Nothing to record.", "`nothing to record`",
                                   "It was a question only.\n\nnothing to record",
                                   "<orbit-record>\n</orbit-record>"])
def test_nothing_to_record_is_an_answer(ws, reply):
    record = parse(ws, reply)
    assert record is not None and record.blocks == []


@pytest.mark.parametrize("reply", [
    "", None, "Recorded.", "There is nothing to record about X, but",
    '<orbit-record>\n<add path="orbital/PROJECT_STATE.md">\n- cut off\n</add>',
    '<orbit-record>\n<add path="orbital/PROJECT_STATE.md">\n- no end\n</orbit-record>',
    '<orbit-record><add path="src/a.py">\n- x\n</add></orbit-record>',
])
def test_no_whole_usable_form_is_no_answer(ws, reply):
    assert parse(ws, reply) is None


def test_bad_blocks_are_skipped_and_named_and_the_good_one_stays(ws):
    record = parse(ws, _form(
        ("add", "src/main.py", "- x"), ("add", "../orbital/PROJECT_STATE.md", "- x"),
        ("remove", D, "- Use SQLite for the cache"), ("remove", G, "- ship"),
        ("remove", I, "- a — b"), ("add", S, "## Next\n- ok")))
    assert [(b.verb, b.rel) for b in record.blocks] == [("add", S)]
    assert len(record.skipped) == 5
    apply(ws, record)
    assert _file(ws, D) == DECISIONS


def test_a_project_folder_with_an_apostrophe_in_its_path(tmp_path, ws):
    ws = str((tmp_path / "ws").rename(tmp_path / "O'Brien's"))
    base = os.path.join(ws, "orbital").replace("\\", "/")
    assert f'<add path="{base}/PROJECT_STATE.md">' in build_text(ws, [], memory_dir=base)
    _apply(ws, _form(("add", f"{base}/PROJECT_STATE.md", "## Next\n- One"),
                     ("remove", f"{base}/PROJECT_STATE.md", "- Tests are red")))
    assert "- One" in _file(ws, S) and "- Tests are red" not in _file(ws, S)


# Windows paths, read with ``ntpath`` so any machine runs these. What only a
# Windows disk knows (short names, links) is not covered by them.
WIN = "C:\\Users\\Pat O'Brien\\My ws"
WIN_FWD = "C:/Users/Pat O'Brien/My ws"


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(record_reply, "_PATH", ntpath)


@pytest.mark.parametrize("rel", record_reply.FILES)
@pytest.mark.parametrize("memory_dir", [WIN + "\\orbital", WIN + "\\orbital\\", WIN_FWD + "/orbital"])
def test_a_windows_worktree_message_names_paths_the_reply_can_use(ws, windows, memory_dir, rel):
    text = build_text(ws, [], memory_dir=memory_dir, goals_missing=True)
    shown = f"{WIN_FWD}/{rel}"
    assert shown in text and "\\" not in text
    record = parse(WIN, _form(("add", shown, "## Next\n- One")))
    assert [b.rel for b in record.blocks] == [rel]
    if rel == S:
        apply(ws, record)
        assert "- One" in _file(ws, S)


@pytest.mark.parametrize("path", [
    WIN + "\\orbital\\PROJECT_STATE.md", WIN + "\\orbital/PROJECT_STATE.md",
    "c:/users/pat o'brien/my ws/Orbital/project_state.md",
    WIN_FWD + "/orbital/PROJECT_STATE.md/", WIN_FWD + "//orbital/./PROJECT_STATE.md",
    (WIN + "\\orbital\\PROJECT_STATE.md").replace("\\", "\\\\"),        # escaped
    "\\\\?\\" + WIN + "\\orbital\\PROJECT_STATE.md",
    "/c/Users/Pat O'Brien/My ws/orbital/PROJECT_STATE.md",              # Git Bash
    "/mnt/c/Users/Pat O'Brien/My ws/orbital/PROJECT_STATE.md",          # WSL
    "orbital\\PROJECT_STATE.md", ".\\orbital\\PROJECT_STATE.md", "orbital\\\\PROJECT_STATE.md",
    "Orbital/project_state.md", "PROJECT_STATE.md", ".\\Project_State.md"])
def test_every_windows_spelling_of_a_memory_file_is_that_file(windows, path):
    for workspace in (WIN, WIN_FWD, WIN + "\\"):
        assert [b.rel for b in parse(workspace, _form(("add", path, "- x"))).blocks] == [S]


@pytest.mark.parametrize("workspace, path", [
    ("\\\\nas\\team\\ws", "//nas/team/ws/orbital/PROJECT_STATE.md"),
    ("\\\\nas\\team\\ws", "\\\\?\\UNC\\nas\\team\\ws\\orbital\\PROJECT_STATE.md"),
    ("\\\\?\\" + WIN, WIN_FWD + "/orbital/PROJECT_STATE.md")])
def test_a_windows_network_or_long_path_project(windows, workspace, path):
    assert [b.rel for b in parse(workspace, _form(("add", path, "- x"))).blocks] == [S]


@pytest.mark.parametrize("path", [
    WIN + "\\PROJECT_STATE.md", WIN + "\\orbital\\ASKS.md", WIN + "\\orbital",
    WIN + "\\orbital\\PROJECT_STATE.md:hidden", WIN + "\\orbital\\backups\\PROJECT_STATE.md",
    WIN + "\\orbital\\..\\PROJECT_STATE.md", "D" + WIN[1:] + "\\orbital\\PROJECT_STATE.md",
    "/d" + WIN_FWD[2:] + "/orbital/PROJECT_STATE.md", "C:orbital\\PROJECT_STATE.md",
    "\\orbital\\PROJECT_STATE.md", "..\\orbital\\PROJECT_STATE.md",
    "orbital\\..\\PROJECT_STATE.md", "src\\PROJECT_STATE.md", "orbital\\project_goals.md"])
def test_no_other_windows_path_is_a_memory_file(windows, path):
    record = parse(WIN, _form(("add", path, "- x"), ("add", S, "- ok")))
    assert [b.lines for b in record.blocks] == [["- ok"]] and len(record.skipped) == 1


# -- applying it ------------------------------------------------------------


def test_add_under_an_existing_heading_and_a_new_one(ws):
    done = _apply(ws, _form(("add", S, "## Focus\n- Login page done\n  in src/login\n\n## Risks\n- Low disk")))
    text = _file(ws, S)
    assert done.added == 2 and done.files == [S]
    focus = text[text.index("## Focus"):text.index("## Next")]
    assert "- Login page done" in focus and "  in src/login" in focus
    assert text.index("## Risks") > text.index("- Ship v2")
    new = _entries(text)["Login page done"]
    assert new.id and new.fields["created"]                  # the app's own hidden line
    assert _entries(text)["Ship v2"].id == "cccc3333"        # the others keep theirs


def test_a_line_added_to_a_parent_section_does_not_land_under_its_last_subsection(ws):
    with open(os.path.join(ws, "orbital", "DECISIONS.md"), "w", encoding="utf-8") as fh:
        fh.write("## A\n- one\n\n### B\n- two\n")
    _apply(ws, _form(("add", D, "## A\n- three")))
    text = _file(ws, D)
    assert text.index("- three") < text.index("### B")


def test_remove_takes_the_detail_and_the_hidden_line_and_stays_removed(ws):
    done = _apply(ws, _form(("remove", S, "- Building the login page")))
    text = _file(ws, S)
    assert done.removed == 1
    assert "login page" not in text and "aaaa1111" not in text
    assert "- Tests are red" in text and "bbbb2222" in text


def test_one_detail_line_can_leave_or_join_alone(ws):
    done = _apply(ws, _form(("remove", S, "  detail of the login page"),
                            ("add", S, "## Focus\n- Building the login page\n  the form is done")))
    text = _file(ws, S)
    assert done.removed == 1 and "detail of the login page" not in text
    entry = _entries(text)["Building the login page"]
    assert entry.id and entry.content_lines[1:] == ["  the form is done"]
    assert text.count("- Building the login page") == 1


def test_a_heading_this_record_emptied_goes_with_its_last_line(ws):
    _apply(ws, _form(("remove", S, "- Ship v2")))
    assert "## Next" not in _file(ws, S)
    _apply(ws, _form(("remove", S, "- Tests are red"), ("add", S, "## Focus\n- Tests are green")))
    assert "## Focus" in _file(ws, S) and "- Tests are green" in _file(ws, S)


def test_a_line_that_matches_nothing_is_noted_and_the_rest_applies(ws):
    done = _apply(ws, _form(("remove", S, "- No such line\n- Tests are red")))
    assert done.removed == 1 and any("No such line" in n for n in done.notes)


def test_supersedes_moves_the_old_decision_to_the_archive(ws):
    _apply(ws, _form(("add", D, "## Storage\n- Use Postgres for the cache\n"
                                "  supersedes: - Use SQLite for the cache")))
    live, archive = _file(ws, D), _file(ws, "orbital/DECISIONS_ARCHIVE.md")
    assert "Use SQLite" not in live and "supersedes: -" not in live
    new = _entries(live)["Use Postgres for the cache"]
    assert "dddd4444" in archive and f"by id:{new.id}]" in archive


def test_the_same_record_twice_changes_nothing(ws):
    reply = _form(
        ("remove", S, "- Tests are red"), ("add", S, "## Focus\n- Tests are green\n  all 40"),
        ("add", D, "## Storage\n- Use Postgres\n  supersedes: - Use SQLite for the cache"),
        ("add", L, "## CI\n- Pin the runner"), ("add", I, "## Code\n- src/ — the app"))
    first = _apply(ws, reply)
    assert set(first.files) == {S, D, L, I}
    before = {f: _file(ws, f) for f in (S, D, L, I, "orbital/DECISIONS_ARCHIVE.md")}
    again = _apply(ws, reply)
    assert again.files == []
    assert {f: _file(ws, f) for f in before} == before


def test_index_takes_one_line_a_place_and_only_named_dead_lines_leave(ws):
    index = "## Code\n- src/ — the app\n  - src/old/ — gone\n- lib/ — helpers\n"
    with open(os.path.join(ws, "orbital", "INDEX.md"), "w", encoding="utf-8") as fh:
        fh.write(index)
    reply = _form(("remove", I, "- src/old/ — gone\n- lib/ — helpers"),
                  ("add", I, "## Code\n- src/ — described again\n- src/new/ — moved here"))
    _apply(ws, reply, dead_lines=["  - src/old/ — gone"])
    text = _file(ws, I)
    assert "src/old/" not in text and "- lib/ — helpers" in text
    assert "described again" not in text and "- src/new/ — moved here" in text


def test_goals_are_written_only_while_missing(ws):
    done = _apply(ws, _form(("add", G, "# First draft\nA shop.")))
    assert done.files == [] and _file(ws, G) == "# Goals\n- ship\n"
    os.unlink(os.path.join(ws, *G.split("/")))
    _apply(ws, _form(("add", G, "# First draft\n\nA shop.\n\n- sells tea")))
    assert _file(ws, G) == "# First draft\n\nA shop.\n\n- sells tea\n"


def test_machine_comments_in_the_reply_are_dropped(ws):
    _apply(ws, _form(("add", S, "## Next\n- New one\n  <!--mem id:fake0000-->")))
    assert "fake0000" not in _file(ws, S)


def test_a_file_that_cannot_be_written_raises_and_a_retry_completes(ws, monkeypatch):
    reply = _form(("add", S, "## Next\n- One"), ("add", L, "## CI\n- Two"))
    from agent_os.agent import memory_entries
    real = memory_entries._atomic_write

    def full_disk(path, text):
        if path.endswith("LESSONS.md"):
            raise OSError("disk full")
        real(path, text)
    monkeypatch.setattr(memory_entries, "_atomic_write", full_disk)
    with pytest.raises(OSError):
        _apply(ws, reply)
    monkeypatch.setattr(memory_entries, "_atomic_write", real)
    _apply(ws, reply)
    assert _file(ws, S).count("- One") == 1 and "- Two" in _file(ws, L)


def test_the_write_is_the_agents_in_the_version_history(ws, monkeypatch):
    import contextlib
    from agent_os import history
    seen = []

    @contextlib.contextmanager
    def rec(path, attrib):
        seen.append((os.path.basename(path), attrib))
        yield
    monkeypatch.setattr(history, "recording", rec)
    _apply(ws, _form(("add", S, "## Next\n- One")))
    assert seen == [("PROJECT_STATE.md", {
        "kind": "tool", "sessions": [{"session_id": SID, "agents": [HANDLE]}]})]


# -- the fork: one more ask, refused tools, the count -------------------------


@pytest.mark.asyncio
async def test_the_fork_is_asked_once_more_and_never_a_third_time(tmp_path, ws):
    fork = _FakeFork(str(tmp_path / "f-1.jsonl"))
    sent = []

    async def turn(text):
        sent.append(text)
        fork.record_reply = "Recorded."
        return "success"
    fork.run_record_turn = turn
    parent = _FakeParent(fork, {})
    made = {}

    def make(**kw):
        made.update(kw)
        return fork
    parent.record_fork = make
    out = await record_fork.run_fork(parent, "ASK", store=None, allow_write=lambda p: True,
                                     refuse_tools=True, again=record_reply.ask_again(ws))
    assert out.ok and out.reply == "Recorded."
    assert sent == ["ASK", record_reply.AGAIN]
    assert made["refuse_tools"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("tool, tool_input", [
    ("Read", {"file_path": "/x"}), ("Edit", {"file_path": "MEM"}), ("Bash", {"command": "ls"}),
    ("ToolSearch", {"query": "x"}), ("mcp__orbital__dispatch", {})])
async def test_no_claude_tool_runs_on_the_reply_path(tmp_path, tool, tool_input):
    parent = _claude_parent(tmp_path)
    parent.record_cut = "u-1"
    fork = parent.record_fork(fork_id="f", allow_write=lambda p: True, refuse_tools=True)
    out = await fork._record_fork_hook({"tool_name": tool, "tool_input": tool_input}, "id", None)
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "<orbit-record>" in out["hookSpecificOutput"]["permissionDecisionReason"]


@pytest.mark.asyncio
async def test_no_codex_write_is_accepted_on_the_reply_path():
    parent = _codex_parent()
    parent.record_cut = "U1"
    fork = parent.record_fork(fork_id="k", allow_write=lambda p: True, refuse_tools=True)
    stdin = _wire(fork)
    fork._fork_change_paths["i1"] = ["/ws/orbital/PROJECT_STATE.md"]
    await fork._answer_for_record_fork("item/fileChange/requestApproval", 7, {"itemId": "i1"})
    assert stdin.frames[-1]["result"] == {"decision": "decline"}


def test_a_claude_fork_counts_its_calls_and_tokens(tmp_path):
    from claude_agent_sdk.types import AssistantMessage, ResultMessage, TextBlock
    parent = _claude_parent(tmp_path)
    parent.record_cut = "u-1"
    fork = parent.record_fork(fork_id="f-1", allow_write=lambda p: True)
    for mid in ("m1", "m1", "m2"):                 # one request, two messages
        fork._message_to_events(AssistantMessage(
            content=[TextBlock(text="x")], model="m", message_id=mid, uuid="u",
            usage={"input_tokens": 1, "output_tokens": 1}))
    with patch("agent_os.budget.ledger.append_event"):
        fork._capture_usage(ResultMessage(
            subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=2,
            session_id="f-1", total_cost_usd=0.02,
            usage={"input_tokens": 3, "output_tokens": 50, "cache_read_input_tokens": 900,
                   "cache_creation_input_tokens": 70}))
    assert fork.record_usage == {"calls": 2, "cache_read": 900, "cache_write": 70,
                                 "input": 3, "output": 50}


# -- the manager ------------------------------------------------------------

REPLY = _form(("add", S, "## Focus\n- The bug in a is fixed"))
TURN = [("d1", [{"tool_name": "Edit", "arguments": {"file_path": "src/a.py"}}])]


async def _turn(mgr, session, tmp_path):
    import asyncio
    await _user_turn(mgr, session, tmp_path, "d1", "fix the bug in a", TURN)
    for _ in range(200):
        await asyncio.sleep(0.01)
        if not mgr._background_tasks:
            break


def _marker(store):
    return store.session_state(record_fork.session_key(PROJECT, SID, HANDLE))


@pytest.mark.asyncio
async def test_the_reply_is_written_by_orbital_in_one_fork(tmp_path, caplog):
    caplog.set_level("INFO")
    mgr, sub, session, ws, store = _rig(tmp_path)
    sub.run_record_fork = AsyncMock(return_value=ForkOutcome(True, "", REPLY, {
        "calls": 1, "cache_read": 1000, "cache_write": 20, "input": 2, "output": 30}))
    await _turn(mgr, session, tmp_path)

    sub.send.assert_not_awaited()
    sub.run_record_fork.assert_awaited_once()
    kwargs = sub.run_record_fork.call_args.kwargs
    assert kwargs["refuse_tools"] is True and kwargs["cut"] == "cut-1"
    text = sub.run_record_fork.call_args.args[3]
    assert 'starts: "fix the bug in a". Everything before it' in text
    entry = _entries(_file(str(ws), S))["The bug in a is fixed"]
    assert entry.id
    assert _marker(store)["recorded_through"] == "d1"
    assert "by reply: 1 call(s), cache read 1000, cache write 20, input 2, output 30" in caplog.text


@pytest.mark.asyncio
async def test_nothing_to_record_moves_the_marker_and_writes_nothing(tmp_path):
    mgr, sub, session, ws, store = _rig(tmp_path)
    sub.run_record_fork = AsyncMock(return_value=ForkOutcome(True, "", "nothing to record"))
    await _turn(mgr, session, tmp_path)
    assert _file(str(ws), S) == "# State\n" and _marker(store)["recorded_through"] == "d1"
    sub.run_record_fork.assert_awaited_once()


@pytest.mark.asyncio
async def test_no_record_in_the_reply_goes_to_the_file_tools(tmp_path, caplog):
    from agent_os.agent.loop import build_worker_memory_record_text
    caplog.set_level("INFO")
    mgr, sub, session, ws, store = _rig(tmp_path)
    one = {"calls": 2, "cache_read": 10, "cache_write": 1, "input": 1, "output": 1}
    sub.run_record_fork = AsyncMock(side_effect=[
        ForkOutcome(True, "", "I updated the file.", one), ForkOutcome(True, "", "Recorded.", one)])
    await _turn(mgr, session, tmp_path)
    second = sub.run_record_fork.call_args_list[1]
    assert "refuse_tools" not in second.kwargs
    boundary = record_fork.boundary_line(record_fork.record_span(session.get_messages(), HANDLE, None))
    assert second.args[3] == build_worker_memory_record_text(["src/a.py"], boundary=boundary)
    assert _marker(store)["recorded_through"] == "d1" and "fork" not in _marker(store)
    assert "by reply, then tools: 4 call(s), cache read 20" in caplog.text


@pytest.mark.asyncio
async def test_a_failed_write_leaves_the_turn_for_the_next_record(tmp_path, monkeypatch):
    mgr, sub, session, ws, store = _rig(tmp_path)
    sub.run_record_fork = AsyncMock(return_value=ForkOutcome(True, "", REPLY))

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(record_reply, "apply", boom)
    await _turn(mgr, session, tmp_path)
    assert _marker(store) == {}                       # not recorded, and the fork stays on


@pytest.mark.asyncio
async def test_a_failed_fork_falls_back_like_before(tmp_path):
    mgr, sub, session, ws, store = _rig(tmp_path, outcome=False)
    await _turn(mgr, session, tmp_path)
    sub.run_record_fork.assert_awaited_once()
    assert _marker(store)["fork"] == "off" and "recorded_through" not in _marker(store)


@pytest.mark.asyncio
async def test_what_follows_a_record_still_happens(tmp_path, monkeypatch):
    """INDEX archive lines come back, named places are marked offered, and
    drafted goals get their confirm card."""
    mgr, sub, session, ws, store = _rig(tmp_path)
    archive_line = "- orbital/DECISIONS_ARCHIVE.md — old decisions"
    (ws / "orbital" / "INDEX.md").write_text(archive_line + "\n", encoding="utf-8")
    (ws / "orbital" / "instructions" / "project_goals.md").unlink()
    notes = SimpleNamespace(places=["src/"], fill_from=1, dead=[(archive_line, ["x"])])
    monkeypatch.setattr(memory_editor, "index_notes_async", AsyncMock(return_value=notes))
    offered = []
    monkeypatch.setattr(memory_editor, "mark_offered", lambda d, places: offered.append(places))
    mgr._confirm_goals = AsyncMock()
    sub.run_record_fork = AsyncMock(return_value=ForkOutcome(True, "", _form(
        ("add", G, "# First draft\n\nA shop."), ("remove", I, archive_line),
        ("add", I, "## Code\n- src/ — the app"))))
    await _turn(mgr, session, tmp_path)
    text = sub.run_record_fork.call_args.args[3]
    assert "This project has no goals yet" in text and "a remove block with the line" in text
    assert "DECISIONS_ARCHIVE.md" in _file(str(ws), I) and "- src/ — the app" in _file(str(ws), I)
    assert offered == [["src/"]]
    mgr._confirm_goals.assert_awaited_once_with(PROJECT, SID)


# -- a state file past its budget ---------------------------------------------


def _over_budget_state(ws):
    """Sixty old topics with detail, one pinned and one touched yesterday."""
    from datetime import date, timedelta
    from agent_os.agent import memory_entries
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    out = ["# State", ""]
    for n in range(60):
        day = yesterday if n == 1 else f"2026-{1 + n // 28:02d}-{1 + n % 28:02d}"
        tag = " tag:pinned" if n == 0 else ""
        out += [f"## Topic {n}", f"- Topic {n} is merged",
                f"  <!--mem id:s{n:07d} created:{day} touched:{day}{tag}-->",
                f"  detail {n} " + "why " * 60, ""]
    text = "\n".join(out)
    with open(os.path.join(ws, "orbital", "PROJECT_STATE.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    assert memory_entries._state_tokens(text) > memory_entries.FILE_BUDGETS["state"]["hard"]
    return text


def test_a_record_on_an_over_budget_state_file_trims_it_by_last_touch(ws):
    from agent_os.agent import memory_entries
    before = _over_budget_state(ws)
    done = _apply(ws, _form(
        ("remove", S, "- Topic 30 is merged"),
        ("add", S, "## Topic 30\n- Topic 30 is released\n  shipped to everyone\n\n"
                   "## Now\n- The record is one call\n  measured today"),
        # New detail under an old entry: that entry was touched now.
        ("add", S, "## Topic 5\n- Topic 5 is merged\n  reopened by the user")))
    assert done.files == [S]

    live, archive = _file(ws, S), _file(ws, "orbital/PROJECT_STATE_ARCHIVE.md")
    # The rule of the whole file, detail counted: under the soft budget, and
    # what is left is a fixed point of that rule.
    assert memory_entries._state_tokens(live) <= memory_entries.FILE_BUDGETS["state"]["soft"]
    assert memory_entries.split_state_by_recency(live)[1] == []
    kept, moved = _entries(live), _entries(archive)
    # What the record wrote, the pinned entry and yesterday's stay whole.
    for title, detail in (("Topic 30 is released", "  shipped to everyone"),
                          ("The record is one call", "  measured today"),
                          ("Topic 5 is merged", "  reopened by the user"),
                          ("Topic 0 is merged", None), ("Topic 1 is merged", None)):
        assert title in kept and (detail is None or detail in kept[title].content_lines)
    # Oldest out first; nothing is lost but the one line the record removed.
    old = [n for n in range(2, 60) if n not in (5, 30)]
    left = [n for n in old if f"Topic {n} is merged" in moved]
    assert left and left == old[:len(left)]
    assert all((f"Topic {n} is merged" in kept) != (n in left) for n in old)
    assert all(moved[f"Topic {n} is merged"].id == f"s{n:07d}"
               and any(ln.startswith(f"  detail {n} ") for ln in
                       moved[f"Topic {n} is merged"].content_lines) for n in left)
    # The files as they were before the write are in the backup.
    root = os.path.join(ws, "orbital", "backups")
    [backup] = os.listdir(root)
    with open(os.path.join(root, backup, "PROJECT_STATE.md"), encoding="utf-8") as fh:
        assert fh.read() == before


def test_a_failed_backup_or_archive_moves_nothing_and_keeps_the_record(ws, monkeypatch):
    before = _over_budget_state(ws)
    monkeypatch.setattr(memory_editor, "backup_live_files", lambda *a, **k: None)
    _apply(ws, _form(("add", S, "## Now\n- Recorded anyway")))
    kept = _entries(_file(ws, S))
    assert set(_entries(before)) | {"Recorded anyway"} == set(kept)
    assert _file(ws, "orbital/PROJECT_STATE_ARCHIVE.md") is None
