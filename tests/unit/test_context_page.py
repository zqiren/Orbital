# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The project context page's data (agent_os/context_page): every figure is
a recorded one or absent, and nothing is written."""

from __future__ import annotations

import json
import os

import pytest

from agent_os.context_page import artifacts as art
from agent_os.context_page import memory
from agent_os.context_page import page
from agent_os.context_page import tokens as tok


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _jsonl(path, rows, *, newline_last=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    body = "\n".join(json.dumps(r) for r in rows)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body + ("\n" if newline_last else ""))


def _snapshot(root):
    out = {}
    for d, _dirs, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            st = os.stat(p)
            out[p] = (st.st_size, st.st_mtime_ns)
    return out


DECISIONS = """## Product
- Ship the dashboard first
  <!--mem id:d1 created:2026-11-20 touched:2026-11-21 by:claude-code-->
- Keep the composer as is
  <!--mem id:d2 created:2026-11-22 touched:2026-11-25-->
"""

LESSONS = """- Read the ledger incrementally
  <!--mem id:l1 created:2026-11-23 touched:2026-11-23-->
"""


# -------------------------------------------------------------- memory

def test_memory_reads_four_files_with_entries(tmp_path):
    ws = str(tmp_path)
    _write(os.path.join(ws, "orbital", "DECISIONS.md"), DECISIONS)
    _write(os.path.join(ws, "orbital", "LESSONS.md"), LESSONS)
    _write(os.path.join(ws, "orbital", "instructions", "project_goals.md"), "Make the page real.\n")
    mem = memory.read_memory(ws)
    keys = [f["key"] for f in mem["files"]]
    assert keys == ["goals", "state", "decisions", "lessons"]
    by = {f["key"]: f for f in mem["files"]}
    assert [e["text"] for e in by["decisions"]["entries"]] == ["Ship the dashboard first", "Keep the composer as is"]
    assert by["decisions"]["entries"][0]["by"] == "claude-code"
    assert by["decisions"]["entries"][0]["section"] == "Product"
    assert by["state"]["exists"] is False and by["state"]["entries"] == []
    assert by["goals"]["tokens"] > 0 and by["goals"]["budget"] is None
    assert by["decisions"]["budget"]["soft"] > 0
    assert mem["loads"] == sum(f["loads"] for f in mem["files"])


def test_memory_of_a_folder_with_no_orbital(tmp_path):
    mem = memory.read_memory(str(tmp_path))
    assert mem["exists"] is False
    assert all(not f["exists"] and f["entries"] == [] for f in mem["files"])
    assert mem["loads"] == 0


# -------------------------------------------------------------- tokens

def test_ledger_sums_the_four_fields_per_session_and_agent(tmp_path):
    p = str(tmp_path / "usage.jsonl")
    _jsonl(p, [
        {"session_id": "s1", "source": "management", "uncached_input": 10, "cache_read": 100, "cache_write": 5, "output": 7},
        {"session_id": "s1", "source": "subagent:claude-code", "uncached_input": 1, "cache_read": 0, "cache_write": 0, "output": 2},
        {"session_id": "s2", "source": "subagent:codex", "uncached_input": 4, "cache_read": 0, "cache_write": 0, "output": 4},
        {"session_id": "s3", "source": "weird", "uncached_input": 4},
    ])
    got = tok.read_ledger(p)
    assert got == {"s1": {"orbital": 122, "claude-code": 3}, "s2": {"codex": 8}}


def test_ledger_reads_only_whole_lines_and_continues(tmp_path):
    p = str(tmp_path / "usage.jsonl")
    row = {"session_id": "s1", "source": "management", "uncached_input": 1, "cache_read": 0, "cache_write": 0, "output": 1}
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n" + json.dumps(row)[:20])   # a line still being written
    assert tok.read_ledger(p) == {"s1": {"orbital": 2}}
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    assert tok.read_ledger(p) == {"s1": {"orbital": 4}}


def test_ledger_missing_is_empty(tmp_path):
    assert tok.read_ledger(str(tmp_path / "nope.jsonl")) == {}


def _claude_reply(mid, n, ts="2026-11-20T10:00:00Z"):
    return {"type": "assistant", "timestamp": ts,
            "message": {"id": mid, "usage": {"input_tokens": n, "output_tokens": 1,
                                             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}}


def test_claude_counts_a_copied_reply_once_and_adds_sub_agents(tmp_path):
    folder = tmp_path / "proj"
    a = str(folder / "a.jsonl")
    b = str(folder / "b.jsonl")
    _jsonl(a, [_claude_reply("m1", 9, "2026-11-20T10:00:00Z"), _claude_reply("m2", 19, "2026-11-20T10:01:00Z")])
    # b resumed a: it copies m1 and adds m3
    _jsonl(b, [_claude_reply("m1", 9, "2026-11-21T10:00:00Z"), _claude_reply("m3", 29, "2026-11-21T10:01:00Z")])
    _jsonl(str(folder / "a" / "subagents" / "x.jsonl"), [_claude_reply("m9", 4, "2026-11-20T10:02:00Z")])
    got = tok.native_tokens([("claude-code", a), ("claude-code", b)])
    assert got[a] == 10 + 20 + 5
    assert got[b] == 30


def test_codex_reads_usage_records_and_no_usage_is_none(tmp_path):
    with_usage = str(tmp_path / "r1.jsonl")
    _jsonl(with_usage, [
        {"type": "session_meta", "payload": {"id": "t1"}},
        {"type": "token_usage_record", "payload": {"response_id": "r1", "usage": {"total_tokens": 50}}},
        {"type": "token_usage_record", "payload": {"response_id": "r2", "usage": {"total_tokens": 70}}},
    ])
    none = str(tmp_path / "r2.jsonl")
    _jsonl(none, [{"type": "session_meta", "payload": {"id": "t2"}}])
    got = tok.native_tokens([("codex", with_usage), ("codex", none), ("pi", "/x/y.jsonl")])
    assert got == {with_usage: 120, none: None, "/x/y.jsonl": None}


# -------------------------------------------------------------- artifacts

@pytest.mark.parametrize("rel,ok", [
    ("docs/plan.md", True), ("site/index.html", True), ("deck.pptx", True), ("report.pdf", True),
    ("src/app.py", False), ("data.csv", False), ("shot.png", False),
    ("orbital/DECISIONS.md", False), ("AGENTS.md", False), ("CLAUDE.md", False),
    (".claude/notes.md", False), ("a/.codex/x.md", False),
    ("cut/final.mp4", True), ("raw/take.MOV", True), ("clip.webm", True), ("a.m4v", True),
])
def test_artifact_rule(rel, ok):
    assert art.is_artifact(rel) is ok


def _version(path, kind, attrib, ts="2026-11-25T10:00:00+00:00"):
    return {"v": 1, "ts": ts, "path": path, "sha": "x", "kind": kind, "attrib": attrib}


def test_versions_keep_writes_with_one_session(tmp_path):
    ws = str(tmp_path)
    _jsonl(art.versions_path(ws), [
        _version("a.md", "create", {"kind": "tool", "sessions": [{"session_id": "s1", "agents": ["orbital"]}]}),
        _version("a.md", "modify", {"kind": "running", "sessions": [{"session_id": "s1", "agents": ["claude-code"]},
                                                                    {"session_id": "s2", "agents": ["codex"]}],
                                    "ambiguous": True}),
        _version("b.md", "baseline", {"kind": "outside"}),
        _version("c.pdf", "seen", {"kind": "running", "sessions": [{"session_id": "s2", "agents": ["codex"]}]}),
        _version("orbital/DECISIONS.md", "modify", {"kind": "user"}),
    ])
    rows = art.read_versions(ws)
    assert [(r["path"], r["kind"], [s["session_id"] for s in r["sessions"]]) for r in rows] == [
        ("a.md", "create", ["s1"]), ("a.md", "modify", []), ("c.pdf", "create", ["s2"]),
        ("orbital/DECISIONS.md", "modify", []),
    ]
    assert art.memory_writers(rows, "orbital/DECISIONS.md")["you"] is True


# -------------------------------------------------------------- assembly

def _entry(sid, *, at="2026-11-25T10:00:00+00:00", pinned=None, imported=None, trigger=None, name=None):
    e = {"session_id": sid, "session_uuid": sid, "last_activity_at": at, "pinned_target": pinned,
         "trigger_type": trigger, "origin": None, "name": name or sid}
    if imported:
        e["imported"] = imported
    return e


def _mem(ws):
    return memory.read_memory(ws)


def test_build_counts_sessions_tokens_and_artifacts(tmp_path):
    ws = str(tmp_path)
    _write(os.path.join(ws, "site", "index.html"), "<p>x</p>")
    _write(os.path.join(ws, "orbital", "DECISIONS.md"), DECISIONS)
    entries = [
        _entry("o1"),                                     # Orbital manager session
        _entry("c1", pinned="claude-code"),               # pinned to Claude Code
        _entry("k1", pinned="kimi-code"),                 # an agent with no record
        _entry("imp_codex_x", imported={"agent": "codex", "native_id": "x", "materialized": False}),
        _entry("run1", trigger="schedule"),               # an automation run: not listed
    ]
    ledger = {"o1": {"orbital": 100, "claude-code": 40}, "c1": {"claude-code": 60},
              "imp_codex_x": {"codex": 999, "orbital": 5}, "run1": {"orbital": 7}}
    versions = [
        {"path": "site/index.html", "ts": "2026-11-25T09:00:00+00:00", "kind": "create",
         "sessions": [{"session_id": "o1", "agents": ["orbital"]}], "user": False, "orbital": False},
        {"path": "site/index.html", "ts": "2026-11-25T11:00:00+00:00", "kind": "modify",
         "sessions": [{"session_id": "c1", "agents": ["claude-code"]}], "user": False, "orbital": False},
        {"path": "src/x.py", "ts": "2026-11-25T11:00:00+00:00", "kind": "modify",
         "sessions": [{"session_id": "c1", "agents": ["claude-code"]}], "user": False, "orbital": False},
        {"path": "orbital/DECISIONS.md", "ts": "2026-11-26T11:00:00+00:00", "kind": "modify",
         "sessions": [{"session_id": "c1", "agents": ["claude-code"]}], "user": False, "orbital": False},
    ]
    ledger["imp_codex_x"]["codex"] = 200              # what the ledger saw of it: its transcript holds more
    out = page.build(workspace=ws, entries=entries, ledger=ledger,
                     native={"/n/x.jsonl": 300}, native_paths={"imp_codex_x": "/n/x.jsonl"},
                     native_written={}, versions=versions, mem=_mem(ws),
                     unfinished={"c1": {"cause": "usage_limit", "resets_at": None}})
    by = {s["id"]: s for s in out["sessions"]}
    assert set(by) == {"o1", "c1", "k1", "imp_codex_x"}     # the automation run is not a conversation
    assert by["o1"]["tokens"] == 140
    assert by["c1"]["tokens"] == 60 and by["c1"]["unfinished"] and by["c1"]["cause"] == "usage_limit"
    assert by["k1"]["tokens"] is None                       # no record: no figure
    # imported: its transcript's own tokens, not the same agent's ledger rows on top
    assert by["imp_codex_x"]["tokens"] == 300 + 5
    # the project's spend: the automation run's rows count too
    assert out["tokens"] == 140 + 60 + 305 + 7
    ba = out["by_agent"]
    # each session of the column once, under its own agent (automation runs too)
    assert ba["orbital"]["sessions"] == 2                   # o1, and the automation run
    assert ba["claude-code"]["sessions"] == 1               # c1 (o1 only had it as a worker)
    assert ba["kimi-code"]["sessions"] == 1 and ba["kimi-code"]["tokens"] is None
    assert ba["codex"]["sessions"] == 1 and ba["codex"]["tokens"] == 300
    assert ba["orbital"]["tokens"] == 100 + 5 + 7 and ba["claude-code"]["tokens"] == 100
    assert sum(b["sessions"] for b in ba.values()) == len(entries)
    # artifacts: index.html only (code and memory are not artifacts)
    assert [a["rel"] for a in out["artifacts"]] == ["site/index.html"]
    a = out["artifacts"][0]
    assert a["agents"] == {"orbital": 1, "claude-code": 1} and a["sessions"] == 2 and a["exists"]
    assert by["o1"]["artifacts"] == 1 and by["k1"]["artifacts"] == 0
    # memory: who wrote DECISIONS (an entry's mark and the file's history)
    dec = next(f for f in out["memory"]["files"] if f["key"] == "decisions")
    assert set(dec["writers"]) == {"claude-code"} and dec["count"] == 2
    assert dec["last"] == "2026-11-26"
    assert out["learnings"] == 2


def test_build_of_an_empty_project_has_no_figures(tmp_path):
    ws = str(tmp_path)
    out = page.build(workspace=ws, entries=[], ledger={}, native={}, native_paths={},
                     native_written={}, versions=[], mem=_mem(ws), unfinished={})
    assert out["sessions"] == [] and out["artifacts"] == [] and out["by_agent"] == {}
    assert out["tokens"] is None and out["learnings"] == 0
    assert out["tokens_fresh"] is None and out["tokens_by_day"] == []


def test_files_an_automation_run_wrote_are_artifacts_of_the_project(tmp_path):
    """launch-vid: every page its automations wrote was dropped (their runs are
    not listed sessions), so the page found 0 artifacts. A write of any session
    of the project counts, listed or not; ``orbital/**`` still does not."""
    ws = str(tmp_path)
    entries = [
        _entry("o1"),
        _entry("run1", trigger="schedule", pinned="claude-code", name="Daily digest"),
        _entry("mem1"),
    ]
    entries[2]["origin"] = "memory"
    v = lambda path, sid, agent, kind="create", ts="2026-11-25T09:00:00+00:00": {   # noqa: E731
        "path": path, "ts": ts, "kind": kind, "sessions": [{"session_id": sid, "agents": [agent]}],
        "user": False, "orbital": False}
    versions = [
        v("site/index.html", "o1", "orbital"),
        v("content-ai/day-1.md", "run1", "claude-code"),
        v("content-ai/day-1.md", "run1", "claude-code", "modify", "2026-11-25T10:00:00+00:00"),
        v("content-ai/day-2.md", "run1", "claude-code"),
        v("site/index.html", "run1", "claude-code", "modify", "2026-11-25T11:00:00+00:00"),
        v("orbital/LESSONS.md", "run1", "claude-code", "modify"),          # memory: never an artifact
        v("orbital/DECISIONS.md", "mem1", "orbital", "modify"),
        v("notes/old.md", "gone_session", "codex"),                        # a session since deleted
    ]
    out = page.build(workspace=ws, entries=entries, ledger={}, native={}, native_paths={},
                     native_written={}, versions=versions, mem=_mem(ws), unfinished={})
    arts = {a["rel"]: a for a in out["artifacts"]}
    assert set(arts) == {"site/index.html", "content-ai/day-1.md", "content-ai/day-2.md", "notes/old.md"}
    day1 = arts["content-ai/day-1.md"]
    assert day1["agents"] == {"claude-code": 2} and day1["sessions"] == 1
    # the lineage keeps the run's real id (not a listed session: the page names no session for it)
    assert [(r["session"], r["edits"], r["created"]) for r in day1["lineage"]] == [("run1", 2, True)]
    assert arts["site/index.html"]["agents"] == {"orbital": 1, "claude-code": 1}
    assert arts["notes/old.md"]["agents"] == {"codex": 1}
    # counted for its agent
    assert out["by_agent"]["claude-code"]["artifacts"] == 3 and out["by_agent"]["claude-code"]["edits"] == 4
    # automation runs stay out of the sessions; a listed session's own count is unchanged
    assert [s["id"] for s in out["sessions"]] == ["o1"]
    assert out["sessions"][0]["artifacts"] == 1
    assert out["sessions"][0]["agents"] == ["orbital"]


def test_files_found_in_the_folder_that_no_agent_wrote(tmp_path):
    """The folder's own files (the user's, a command's, from before the
    history) are listed too, with no agent; skipped: hidden folders, the
    agents' own, dependency and build folders, symlinks, code and images."""
    ws = str(tmp_path)
    for rel in ("notes/plan.md", "video/final.mp4", "deck.pdf", "orbital/LESSONS.md", ".hidden/x.md",
                "node_modules/pkg/readme.md", "dist/index.html", "venv2/lib/x.md", "app.py", "shot.png",
                ".claude/notes.md", "AGENTS.md", "site/index.html"):
        _write(os.path.join(ws, *rel.split("/")), "x")
    _write(os.path.join(ws, "venv2", "pyvenv.cfg"), "home = /usr")
    os.symlink(os.path.join(ws, "notes"), os.path.join(ws, "linked"))
    os.utime(os.path.join(ws, "deck.pdf"), (1764000000, 1764000000))
    found = art.found_files(ws)
    assert sorted(found) == ["deck.pdf", "notes/plan.md", "site/index.html", "video/final.mp4"]
    assert found["deck.pdf"].startswith("2025-11-24T")
    # site/index.html was written by a session: an agent's artifact, not listed twice
    versions = [{"path": "site/index.html", "ts": "2026-11-25T09:00:00+00:00", "kind": "create",
                 "sessions": [{"session_id": "o1", "agents": ["orbital"]}], "user": False, "orbital": False}]
    out = page.build(workspace=ws, entries=[_entry("o1")], ledger={}, native={}, native_paths={},
                     native_written={}, versions=versions, mem=_mem(ws), unfinished={}, found=found)
    arts = {a["rel"]: a for a in out["artifacts"]}
    assert sorted(arts) == ["deck.pdf", "notes/plan.md", "site/index.html", "video/final.mp4"]
    assert out["artifacts"][0]["rel"] == "site/index.html"          # an agent's work first
    deck = arts["deck.pdf"]
    assert deck["agents"] == {} and deck["edits"] == 0 and deck["sessions"] == 0 and deck["lineage"] == []
    assert deck["exists"] is True and deck["first_at"] == deck["at"] == found["deck.pdf"]
    # the per-agent and per-session counts stay agent-made
    assert out["by_agent"]["orbital"]["artifacts"] == 1 and out["sessions"][0]["artifacts"] == 1


def test_found_files_are_cached_and_see_a_new_file(tmp_path):
    ws = str(tmp_path)
    _write(os.path.join(ws, "a", "one.md"), "x")
    assert sorted(art.found_files(ws)) == ["a/one.md"]
    _write(os.path.join(ws, "a", "two.md"), "x")
    os.utime(os.path.join(ws, "a"), ns=(os.stat(os.path.join(ws, "a")).st_mtime_ns + 10**9,) * 2)
    assert sorted(art.found_files(ws)) == ["a/one.md", "a/two.md"]
    os.remove(os.path.join(ws, "a", "one.md"))
    os.utime(os.path.join(ws, "a"), ns=(os.stat(os.path.join(ws, "a")).st_mtime_ns + 2 * 10**9,) * 2)
    assert sorted(art.found_files(ws)) == ["a/two.md"]


def test_build_imported_session_edits_become_artifacts(tmp_path):
    ws = str(tmp_path)
    entries = [_entry("imp_claude-code_a", imported={"agent": "claude-code", "native_id": "a"})]
    out = page.build(workspace=ws, entries=entries, ledger={}, native={}, native_paths={},
                     native_written={"imp_claude-code_a": {"notes/plan.md": (3, True), "x.py": (1, False)}},
                     versions=[], mem=_mem(ws), unfinished={})
    assert [(a["rel"], a["agents"]) for a in out["artifacts"]] == [("notes/plan.md", {"claude-code": 3})]
    assert out["artifacts"][0]["exists"] is False


def test_project_context_reads_disk_and_writes_nothing(tmp_path):
    ws = str(tmp_path / "ws")
    _write(os.path.join(ws, "orbital", "DECISIONS.md"), DECISIONS)
    _write(os.path.join(ws, "drafts", "hero.md"), "# Hero")
    _jsonl(os.path.join(ws, "orbital", "ledger", "usage.jsonl"), [
        {"session_id": "s1", "source": "management", "uncached_input": 5, "cache_read": 5, "cache_write": 0, "output": 5},
    ])
    _jsonl(art.versions_path(ws), [
        _version("drafts/hero.md", "create", {"kind": "tool", "sessions": [{"session_id": "s1", "agents": ["orbital"]}]}),
    ])
    before = _snapshot(ws)
    out = page.project_context({"project_id": "p1", "name": "P", "workspace": ws},
                               [_entry("s1")], scanner=None, left_off=None)
    assert _snapshot(ws) == before
    assert {k: out["project"][k] for k in ("id", "name", "workspace", "exists")} == {
        "id": "p1", "name": "P", "workspace": os.path.normpath(ws), "exists": True}
    assert out["tokens"] == 15
    assert out["by_agent"]["orbital"]["sessions"] == 1
    assert [a["rel"] for a in out["artifacts"]] == ["drafts/hero.md"]


def test_an_imported_session_continued_here_keeps_its_tokens(tmp_path, monkeypatch):
    """Opening an imported Codex session gives its native thread to Orbital's
    worker (a sub_agent_thread record), and the native listing then counts it
    as Orbital's own and leaves it out. The page still reads its transcript:
    the total must not shrink because a session was opened."""
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    home = tmp_path / "home"
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    monkeypatch.setenv("ORBITAL_CODEX_HOME", str(home / ".codex"))
    tid = "019a0000-0000-7000-8000-000000000001"
    rollout = str(home / ".codex" / "sessions" / "2026" / "11" / "20" / f"rollout-2026-11-20T10-00-00-{tid}.jsonl")
    _jsonl(rollout, [
        {"timestamp": "2026-11-20T10:00:00Z", "type": "session_meta", "payload": {"id": tid, "cwd": ws, "originator": "codex_cli_rs"}},
        {"timestamp": "2026-11-20T10:00:00Z", "type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix the page"}]}},
        {"timestamp": "2026-11-20T10:05:00Z", "type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"total_tokens": 700}, "last_token_usage": {"total_tokens": 700}}}},
    ])
    sid = "imp_codex_019a00000000"
    entry = _entry(sid, imported={"agent": "codex", "native_id": tid, "materialized": False})
    project = {"project_id": "p1", "name": "P", "workspace": ws}
    before = page.project_context(project, [entry], scanner=None, left_off=None)
    assert before["sessions"][0]["tokens"] == 700
    # Opened and continued here: the folder's session log now holds the thread.
    _jsonl(os.path.join(ws, "orbital", "sessions", f"{sid}.jsonl"), [
        {"role": "meta", "event": "session_start", "session_id": sid, "session_uuid": sid,
         "imported_from": {"agent": "codex", "native_id": tid}, "timestamp": "2026-11-29T10:00:00+00:00"},
        {"role": "meta", "event": "sub_agent_thread", "handle": "codex", "timestamp": "2026-11-29T10:00:01+00:00",
         "thread": {"session_id": tid, "rollout_path": rollout}},
    ])
    after = page.project_context(project, [{**entry, "imported": {**entry["imported"], "materialized": True}}],
                                 scanner=None, left_off=None)
    assert after["sessions"][0]["tokens"] == 700
    assert after["tokens"] == 700


# -------------------------------------------------------------- tokens by day

from datetime import timedelta, timezone  # noqa: E402

UTC8 = timezone(timedelta(hours=8))


@pytest.fixture
def east8(monkeypatch):
    """The machine's local zone, fixed at UTC+8 (no TZ/tzset: works on Windows)."""
    monkeypatch.setattr(tok, "LOCAL_TZ", UTC8)


def _series_sum(out):
    return sum(d["tokens"] for d in out["tokens_by_day"])


def test_local_day_reads_the_local_calendar_day(east8):
    assert tok.local_day("2026-11-20T17:30:00Z") == "2026-11-21"          # 01:30 next day in UTC+8
    assert tok.local_day("2026-11-20T10:00:00+00:00") == "2026-11-20"
    assert tok.local_day("2026-11-20T23:00:00") == "2026-11-20"            # no zone: already local wall time
    assert tok.local_day("nope") is None and tok.local_day(None) is None


def test_ledger_days_by_session_agent_and_local_day(tmp_path, east8):
    p = str(tmp_path / "usage.jsonl")
    _jsonl(p, [
        {"ts": "2026-11-20T10:00:00+00:00", "session_id": "s1", "source": "management", "uncached_input": 10, "cache_read": 0, "cache_write": 0, "output": 0},
        {"ts": "2026-11-20T17:00:00+00:00", "session_id": "s1", "source": "management", "uncached_input": 5, "cache_read": 0, "cache_write": 0, "output": 0},
        {"ts": "2026-11-21T01:00:00+00:00", "session_id": "s1", "source": "subagent:codex", "uncached_input": 3, "cache_read": 0, "cache_write": 0, "output": 0},
        {"session_id": "s1", "source": "management", "uncached_input": 2, "cache_read": 0, "cache_write": 0, "output": 0},   # no time
    ])
    assert tok.read_ledger(p) == {"s1": {"orbital": 17, "codex": 3}}
    assert tok.read_ledger_days(p) == {"s1": {"orbital": {"2026-11-20": 10, "2026-11-21": 5, None: 2},
                                              "codex": {"2026-11-21": 3}}}


def test_native_days_follow_each_reply_and_sum_to_its_tokens(tmp_path, east8):
    folder = tmp_path / "proj"
    a, b = str(folder / "a.jsonl"), str(folder / "b.jsonl")
    _jsonl(a, [_claude_reply("m1", 9, "2026-11-20T10:00:00Z"), _claude_reply("m2", 19, "2026-11-22T10:01:00Z")])
    _jsonl(b, [_claude_reply("m1", 9, "2026-11-25T10:00:00Z"), _claude_reply("m3", 29, "2026-11-25T10:01:00Z")])
    _jsonl(str(folder / "a" / "subagents" / "x.jsonl"), [_claude_reply("m9", 4, "2026-11-22T20:02:00Z")])
    rollout = str(tmp_path / "r.jsonl")
    _jsonl(rollout, [
        {"timestamp": "2026-11-23T10:00:00Z", "type": "session_meta", "payload": {"id": "t1"}},
        {"timestamp": "2026-11-23T10:05:00Z", "type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"total_tokens": 700}, "last_token_usage": {"total_tokens": 700}}}},
        {"timestamp": "2026-11-23T10:05:01Z", "type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"total_tokens": 700}, "last_token_usage": {"total_tokens": 700}}}},
        {"timestamp": "2026-11-24T18:00:00Z", "type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"total_tokens": 1000}, "last_token_usage": {"total_tokens": 300}}}},
    ])
    tokens, days = tok.native_usage([("claude-code", a), ("claude-code", b), ("codex", rollout), ("pi", "/x.jsonl")])
    assert tokens[a] == 35 and tokens[b] == 30 and tokens[rollout] == 1000 and tokens["/x.jsonl"] is None
    # a's sub-agent reply at 20:02 UTC is the 23rd in UTC+8; b's copy of m1 is counted in a, on a's day
    assert days[a] == {"2026-11-20": 10, "2026-11-22": 20, "2026-11-23": 5}
    assert days[b] == {"2026-11-25": 30}
    assert days[rollout] == {"2026-11-23": 700, "2026-11-25": 300}
    for p in (a, b, rollout):
        assert sum(days[p].values()) == tokens[p]


def test_build_series_sums_to_the_total_on_local_days_up_to_today(tmp_path):
    ws = str(tmp_path)
    entries = [
        _entry("o1", at="2026-11-26T10:00:00+00:00"),
        _entry("imp_codex_x", at="2026-11-28T10:00:00+00:00",
               imported={"agent": "codex", "native_id": "x", "materialized": True}),
        _entry("run1", trigger="schedule"),                       # not listed, but its tokens are the project's
    ]
    # the imported session's codex rows (250) are part of its transcript (300): not added on top
    ledger = {"o1": {"orbital": 140}, "imp_codex_x": {"codex": 250, "orbital": 5}, "run1": {"orbital": 7}}
    ledger_days = {"o1": {"orbital": {"2026-11-20": 100, None: 40}},
                   "imp_codex_x": {"codex": {"2026-11-28": 250}, "orbital": {"2026-11-28": 5}},
                   "run1": {"orbital": {"2026-11-29": 7}}}
    out = page.build(workspace=ws, entries=entries, ledger=ledger, ledger_days=ledger_days,
                     native={"/n/x.jsonl": 300}, native_days={"/n/x.jsonl": {"2026-11-22": 200, "2026-11-23": 100}},
                     native_paths={"imp_codex_x": "/n/x.jsonl"}, native_written={}, versions=[], mem=_mem(ws),
                     unfinished={}, today="2026-11-29")
    assert out["tokens"] == 140 + 305 + 7
    series = out["tokens_by_day"]
    assert _series_sum(out) == out["tokens"]
    assert [d["day"] for d in series] == [f"2026-11-{n}" for n in range(20, 30)]   # every day, first to today
    by = {d["day"]: d["tokens"] for d in series}
    assert by["2026-11-20"] == 100
    assert by["2026-11-26"] == 40                 # the undated rows: the session's last activity day
    assert by["2026-11-22"] == 200 and by["2026-11-23"] == 100   # the imported session on its transcript's own days
    assert by["2026-11-28"] == 5                  # its manager rows; the codex ledger rows are its transcript's
    assert by["2026-11-29"] == 7                  # the automation run's rows, on their own day
    assert by["2026-11-21"] == 0


def test_build_series_without_day_data_lands_on_last_activity(tmp_path):
    ws = str(tmp_path)
    out = page.build(workspace=ws, entries=[_entry("o1", at="2026-11-27T10:00:00+00:00")], ledger={"o1": {"orbital": 50}},
                     native={}, native_paths={}, native_written={}, versions=[], mem=_mem(ws), unfinished={},
                     today="2026-11-29")
    assert out["tokens_by_day"] == [{"day": "2026-11-27", "tokens": 50, "fresh": 0},
                                    {"day": "2026-11-28", "tokens": 0, "fresh": 0},
                                    {"day": "2026-11-29", "tokens": 0, "fresh": 0}]


def test_build_series_a_future_row_counts_today(tmp_path):
    ws = str(tmp_path)
    out = page.build(workspace=ws, entries=[_entry("o1")], ledger={"o1": {"orbital": 9}},
                     ledger_days={"o1": {"orbital": {"2026-11-28": 4, "2026-12-02": 5}}},
                     ledger_fresh={"o1": {"orbital": 3}}, ledger_fresh_days={"o1": {"orbital": {"2026-11-28": 1, "2026-12-02": 2}}},
                     native={}, native_paths={}, native_written={}, versions=[], mem=_mem(ws), unfinished={},
                     today="2026-11-29")
    assert out["tokens_by_day"] == [{"day": "2026-11-28", "tokens": 4, "fresh": 1},
                                    {"day": "2026-11-29", "tokens": 5, "fresh": 2}]
    assert out["tokens_fresh"] == 3


def test_build_series_is_empty_with_no_figure(tmp_path):
    ws = str(tmp_path)
    out = page.build(workspace=ws, entries=[_entry("k1", pinned="kimi-code")], ledger={}, native={}, native_paths={},
                     native_written={}, versions=[], mem=_mem(ws), unfinished={}, today="2026-11-29")
    assert out["tokens"] is None and out["tokens_by_day"] == [] and out["tokens_fresh"] is None


# -------------------------------------------------------------- the project's whole ledger

def test_worker_rows_go_to_the_session_that_ran_the_thread(tmp_path):
    """A worker's ledger rows carry its native thread id; the Orbital session
    that ran the thread (its sub_agent_thread record) gets them."""
    ws = str(tmp_path)
    entries = [_entry("o1", at="2026-11-26T10:00:00+00:00")]
    ledger = {"o1": {"orbital": 100}, "67d9d3f1-native": {"claude-code": 40}, "019a-codex": {"codex": 9}}
    ledger_days = {"o1": {"orbital": {"2026-11-26": 100}}, "67d9d3f1-native": {"claude-code": {"2026-11-25": 40}},
                   "019a-codex": {"codex": {"2026-11-26": 9}}}
    out = page.build(workspace=ws, entries=entries, ledger=ledger, ledger_days=ledger_days, native={}, native_paths={},
                     native_written={}, versions=[], mem=_mem(ws), unfinished={}, today="2026-11-29",
                     threads={"67d9d3f1-native": ["o1"], "019a-codex": ["o1"]})
    s = out["sessions"][0]
    assert s["tokens"] == 149 and s["token_agents"] == {"orbital": 100, "claude-code": 40, "codex": 9}
    assert set(s["agents"]) == {"orbital", "claude-code", "codex"}
    ba = out["by_agent"]
    assert ba["claude-code"]["tokens"] == 40 and ba["codex"]["tokens"] == 9 and ba["orbital"]["tokens"] == 100
    assert out["tokens"] == 149 and _series_sum(out) == 149
    assert {d["day"]: d["tokens"] for d in out["tokens_by_day"]}["2026-11-25"] == 40


def test_rows_of_no_listed_session_still_count(tmp_path):
    """Rows whose session is not in the list (a deleted session, the memory
    session, a thread no record names) are still the project's spend: in the
    total, their agent's tokens and the day series, never a session's."""
    ws = str(tmp_path)
    entries = [_entry("o1", at="2026-11-26T10:00:00+00:00")]
    ledger = {"o1": {"orbital": 100}, "gone_1": {"orbital": 30}, "proj_memory": {"orbital": 20},
              "orphan-thread": {"codex": 8}, "": {"codex": 2}}
    ledger_days = {"o1": {"orbital": {"2026-11-26": 100}}, "gone_1": {"orbital": {"2026-11-20": 30}},
                   "proj_memory": {"orbital": {"2026-11-27": 20}}, "orphan-thread": {"codex": {None: 8}},
                   "": {"codex": {"2026-11-28": 2}}}
    out = page.build(workspace=ws, entries=entries, ledger=ledger, ledger_days=ledger_days, native={}, native_paths={},
                     native_written={}, versions=[], mem=_mem(ws), unfinished={}, today="2026-11-29",
                     threads={"memory-thread": ["proj_memory"]})
    assert [s["id"] for s in out["sessions"]] == ["o1"] and out["sessions"][0]["tokens"] == 100
    assert out["tokens"] == 160
    assert out["by_agent"]["orbital"]["tokens"] == 150 and out["by_agent"]["codex"]["tokens"] == 10
    assert out["by_agent"]["codex"]["sessions"] == 0          # tokens, but no session of its own here
    assert _series_sum(out) == 160
    by = {d["day"]: d["tokens"] for d in out["tokens_by_day"]}
    assert by["2026-11-20"] == 30 and by["2026-11-27"] == 20 and by["2026-11-28"] == 2
    assert by["2026-11-29"] == 8                              # an undated row of no session: today


def test_a_worker_row_of_an_imported_thread_is_not_counted_twice(tmp_path):
    """An imported session's transcript holds every reply of its thread,
    also those Orbital's worker added when it was continued here; that
    worker's ledger rows (under the native id, or the Orbital id the thread
    record maps them to) are not added on top."""
    ws = str(tmp_path)
    entries = [_entry("imp_codex_x", at="2026-11-28T10:00:00+00:00",
                      imported={"agent": "codex", "native_id": "x-native", "materialized": True})]
    ledger = {"x-native": {"codex": 120}, "imp_codex_x": {"orbital": 5}}
    ledger_days = {"x-native": {"codex": {"2026-11-28": 120}}, "imp_codex_x": {"orbital": {"2026-11-28": 5}}}
    common = dict(workspace=ws, entries=entries, ledger=ledger, ledger_days=ledger_days, native={"/n/x.jsonl": 300},
                  native_days={"/n/x.jsonl": {"2026-11-27": 300}}, native_paths={"imp_codex_x": "/n/x.jsonl"},
                  native_written={}, versions=[], mem=_mem(ws), unfinished={}, today="2026-11-29")
    for threads in ({}, {"x-native": ["imp_codex_x"]}):
        out = page.build(**common, threads=threads)
        s = out["sessions"][0]
        assert s["token_agents"] == {"codex": 300, "orbital": 5}
        assert out["tokens"] == 305 and _series_sum(out) == 305
        assert out["by_agent"]["codex"]["tokens"] == 300


def test_an_imported_session_never_counts_less_than_its_ledger_rows(tmp_path):
    """No transcript figure, or one smaller than what the ledger recorded for
    the same agent: the ledger's rows stand (one or the other, never both)."""
    ws = str(tmp_path)
    entries = [_entry("imp_codex_x", imported={"agent": "codex", "native_id": "x-native"}),
               _entry("imp_claude-code_y", imported={"agent": "claude-code", "native_id": "y-native"})]
    ledger = {"x-native": {"codex": 500}, "y-native": {"claude-code": 70}}
    out = page.build(workspace=ws, entries=entries, ledger=ledger, native={"/n/x.jsonl": 300, "/n/y.jsonl": None},
                     native_paths={"imp_codex_x": "/n/x.jsonl", "imp_claude-code_y": "/n/y.jsonl"},
                     native_written={}, versions=[], mem=_mem(ws), unfinished={}, today="2026-11-29")
    by = {s["id"]: s for s in out["sessions"]}
    assert by["imp_codex_x"]["tokens"] == 500 and by["imp_claude-code_y"]["tokens"] == 70
    assert out["tokens"] == 570 and _series_sum(out) == 570


def test_the_total_is_never_less_than_the_ledger(tmp_path, east8):
    """Every row of the project's ledger is in the total and the day series,
    whoever the session was."""
    ws = str(tmp_path / "ws")
    rows = [
        {"ts": "2026-11-20T10:00:00+00:00", "session_id": "o1", "source": "management", "uncached_input": 10, "cache_read": 5, "cache_write": 0, "output": 1},
        {"ts": "2026-11-21T10:00:00+00:00", "session_id": "run1", "source": "management", "uncached_input": 7, "cache_read": 0, "cache_write": 0, "output": 0},
        {"ts": "2026-11-22T10:00:00+00:00", "session_id": "t-claude", "source": "subagent:claude-code", "uncached_input": 3, "cache_read": 90, "cache_write": 4, "output": 2},
        {"ts": "2026-11-23T10:00:00+00:00", "session_id": "t-lost", "source": "subagent:codex", "uncached_input": 6, "cache_read": 0, "cache_write": 0, "output": 1},
        {"ts": "2026-11-24T10:00:00+00:00", "session_id": "deleted_9", "source": "management", "uncached_input": 11, "cache_read": 0, "cache_write": 0, "output": 0},
        {"ts": "2026-11-25T10:00:00+00:00", "session_id": "", "source": "subagent:codex", "uncached_input": 4, "cache_read": 0, "cache_write": 0, "output": 0},
    ]
    _jsonl(os.path.join(ws, "orbital", "ledger", "usage.jsonl"), rows)
    # o1 ran the Claude Code thread t-claude
    _jsonl(os.path.join(ws, "orbital", "sessions", "o1.jsonl"), [
        {"role": "meta", "event": "session_start", "session_id": "o1", "session_uuid": "o1", "timestamp": "2026-11-20T10:00:00+00:00"},
        {"role": "meta", "event": "sub_agent_thread", "handle": "claude-code", "timestamp": "2026-11-22T10:00:00+00:00",
         "thread": {"session_id": "t-claude"}},
    ])
    ledger_sum = sum(sum(r[k] for k in tok.LEDGER_FIELDS) for r in rows)
    out = page.project_context({"project_id": "p1", "name": "P", "workspace": ws},
                               [_entry("o1"), _entry("run1", trigger="file_watch")], scanner=None)
    assert out["tokens"] >= ledger_sum and out["tokens"] == ledger_sum
    assert _series_sum(out) == out["tokens"]
    o1 = out["sessions"][0]
    assert o1["token_agents"] == {"orbital": 16, "claude-code": 99}
    assert out["by_agent"]["codex"]["tokens"] == 11


def test_the_thread_owners_name_each_native_id_s_sessions(tmp_path):
    from agent_os.onboarding.session_import import orbital_thread_ids, orbital_thread_owners
    ws = str(tmp_path)
    sd = os.path.join(ws, "orbital", "sessions")
    _jsonl(os.path.join(sd, "a.jsonl"), [{"role": "meta", "event": "sub_agent_thread", "thread": {"session_id": "n1"}},
                                         {"role": "meta", "event": "sub_agent_thread", "thread": {"session_id": "n2"}}])
    _jsonl(os.path.join(sd, "b.jsonl"), [{"role": "meta", "event": "sub_agent_thread", "thread": {"session_id": "n2"}}])
    _jsonl(os.path.join(sd, "c.jsonl"), [{"role": "user", "content": "hi"}])
    assert orbital_thread_owners(ws) == {"n1": ["a"], "n2": ["a", "b"]}
    assert orbital_thread_ids(ws) == {"n1", "n2"}


def test_project_context_series_from_disk(tmp_path, monkeypatch, east8):
    """Ledger rows on their own local days, an imported Codex session on its
    rollout's days; the series sums to the total and ends today."""
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    home = tmp_path / "home"
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    monkeypatch.setenv("ORBITAL_CODEX_HOME", str(home / ".codex"))
    monkeypatch.setattr(tok, "today", lambda: "2026-11-29")
    _jsonl(os.path.join(ws, "orbital", "ledger", "usage.jsonl"), [
        {"ts": "2026-11-28T17:00:00+00:00", "session_id": "s1", "source": "management", "uncached_input": 5, "cache_read": 5, "cache_write": 0, "output": 5},
    ])
    tid = "019a0000-0000-7000-8000-000000000002"
    rollout = str(home / ".codex" / "sessions" / "2026" / "11" / "20" / f"rollout-2026-11-20T10-00-00-{tid}.jsonl")
    _jsonl(rollout, [
        {"timestamp": "2026-11-20T10:00:00Z", "type": "session_meta", "payload": {"id": tid, "cwd": ws, "originator": "codex_cli_rs"}},
        {"timestamp": "2026-11-20T10:00:00Z", "type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix the page"}]}},
        {"timestamp": "2026-11-20T10:05:00Z", "type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"total_tokens": 700}, "last_token_usage": {"total_tokens": 700}}}},
    ])
    entries = [_entry("s1", at="2026-11-28T17:00:00+00:00"),
               _entry("imp_codex_019a00000000", at="2026-11-20T10:05:00+00:00",
                      imported={"agent": "codex", "native_id": tid, "materialized": False})]
    out = page.project_context({"project_id": "p1", "name": "P", "workspace": ws}, entries, scanner=None, left_off=None)
    assert out["tokens"] == 715
    by = {d["day"]: d["tokens"] for d in out["tokens_by_day"]}
    assert out["tokens_by_day"][0]["day"] == "2026-11-20" and out["tokens_by_day"][-1]["day"] == "2026-11-29"
    assert by["2026-11-20"] == 700 and by["2026-11-29"] == 15      # 17:00 UTC on the 28th is the 29th in UTC+8
    assert _series_sum(out) == out["tokens"]


def test_project_context_of_a_missing_folder(tmp_path):
    out = page.project_context({"project_id": "p1", "name": "P", "workspace": str(tmp_path / "gone")},
                               [_entry("s1")])
    assert out["project"]["exists"] is False
    assert out["sessions"] == [] and out["tokens"] is None and out["tokens_by_day"] == []
    assert out["tokens_fresh"] is None


# -------------------------------------------------------------- the route

def test_route_answers_and_404s(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from agent_os.api.routes import context_page as route

    ws = str(tmp_path / "ws")
    os.makedirs(ws)

    class Store:
        def get_project(self, pid):
            return {"project_id": "p1", "name": "P", "workspace": ws, "is_scratch": True} if pid == "p1" else None

    class Manager:
        def list_sessions(self, pid):
            return [_entry("s1")]

    route.configure(Store(), Manager(), data_dir=str(tmp_path / "data"))
    app = FastAPI()
    app.include_router(route.router)
    client = TestClient(app)
    r = client.get("/api/v2/projects/p1/context")
    assert r.status_code == 200
    body = r.json()
    assert [s["id"] for s in body["sessions"]] == ["s1"]
    assert body["tokens"] is None and body["stale"] is False
    assert client.get("/api/v2/projects/nope/context").status_code == 404


def _route_client(tmp_path, monkeypatch, request, *, sessions=None):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from agent_os.api.routes import context_page as route

    ws = str(tmp_path / "ws")
    os.makedirs(ws, exist_ok=True)

    class Store:
        def get_project(self, pid):
            return {"project_id": pid, "name": "P", "workspace": ws, "is_scratch": True} if pid == "p1" else None

    class Manager:
        def list_sessions(self, pid):
            return sessions() if sessions else [_entry("s1")]

    data = str(tmp_path / "data")
    route.configure(Store(), Manager(), data_dir=data)
    monkeypatch.setattr(route, "_built", set())
    monkeypatch.setattr(route, "_inflight", {})
    app = FastAPI()
    app.include_router(route.router)
    client = TestClient(app)
    client.__enter__()                 # one event loop for every request (a background build lives on)
    request.addfinalizer(lambda: client.__exit__(None, None, None))
    return client, route, ws, data


def test_route_serves_the_stored_answer_at_once_then_the_fresh_one(tmp_path, monkeypatch, request):
    """First open after a start: the last answer, kept in the app's data dir,
    marked stale; ``?fresh=1`` answers the fresh build, which is kept."""
    rows = [[_entry("old")]]
    client, route, ws, data = _route_client(tmp_path, monkeypatch, request, sessions=lambda: rows[0])
    first = client.get("/api/v2/projects/p1/context").json()
    assert first["stale"] is False and [s["id"] for s in first["sessions"]] == ["old"]
    stored = os.path.join(data, "context-pages", "p1.json")
    assert os.path.isfile(stored)
    # a new process: nothing built yet, the list has moved on
    monkeypatch.setattr(route, "_built", set())
    rows[0] = [_entry("new")]
    quick = client.get("/api/v2/projects/p1/context").json()
    assert quick["stale"] is True and [s["id"] for s in quick["sessions"]] == ["old"]
    fresh = client.get("/api/v2/projects/p1/context?fresh=1").json()
    assert fresh["stale"] is False and [s["id"] for s in fresh["sessions"]] == ["new"]
    # built in this process now: a plain request builds too
    assert client.get("/api/v2/projects/p1/context").json()["stale"] is False
    with open(stored, encoding="utf-8") as fh:
        assert [s["id"] for s in json.load(fh)["answer"]["sessions"]] == ["new"]
    assert not os.path.exists(os.path.join(ws, "orbital"))          # nothing in the user's folder


@pytest.mark.parametrize("content", ["{not json", json.dumps({"v": 0, "answer": {"sessions": []}}),
                                     json.dumps({"v": 2, "project_id": "other", "answer": {"sessions": []}}),
                                     json.dumps([1, 2]), ""])
def test_route_ignores_a_stored_answer_it_cannot_trust(tmp_path, monkeypatch, request, content):
    """Corrupt, from another version, of another project: built fresh instead."""
    client, route, ws, data = _route_client(tmp_path, monkeypatch, request)
    _write(os.path.join(data, "context-pages", "p1.json"), content)
    body = client.get("/api/v2/projects/p1/context").json()
    assert body["stale"] is False and [s["id"] for s in body["sessions"]] == ["s1"]


def test_route_with_no_data_dir_still_answers(tmp_path, monkeypatch, request):
    client, route, ws, data = _route_client(tmp_path, monkeypatch, request)
    monkeypatch.setattr(route, "_data_dir", None)
    body = client.get("/api/v2/projects/p1/context").json()
    assert body["stale"] is False and [s["id"] for s in body["sessions"]] == ["s1"]


def test_route_does_not_compute_the_left_off_rows(tmp_path, monkeypatch, request):
    """The page draws no unfinished rows: the route does not pay for them; the
    fields stay, empty."""
    from agent_os.onboarding import left_off

    def boom(*a, **k):
        raise AssertionError("left_off_for_project called")
    monkeypatch.setattr(left_off, "left_off_for_project", boom)
    client, route, ws, data = _route_client(tmp_path, monkeypatch, request)
    s = client.get("/api/v2/projects/p1/context").json()["sessions"][0]
    assert s["unfinished"] is False and s["cause"] is None and s["resets_at"] is None


def test_route_ignores_a_stored_answer_of_the_old_version(tmp_path, monkeypatch, request):
    """A v1 answer (stored before the fresh figures existed) has no
    ``tokens_fresh``: it is not served, even for the same project."""
    client, route, ws, data = _route_client(tmp_path, monkeypatch, request)
    assert route.STORE_VERSION == 2
    old = {"project": {"id": "p1"}, "sessions": [{"id": "old"}], "by_agent": {}, "tokens": 5,
           "tokens_by_day": [{"day": "2026-11-29", "tokens": 5}]}
    _write(os.path.join(data, "context-pages", "p1.json"), json.dumps({"v": 1, "project_id": "p1", "answer": old}))
    assert route._stored("p1") is None
    body = client.get("/api/v2/projects/p1/context").json()
    assert body["stale"] is False and [s["id"] for s in body["sessions"]] == ["s1"]
    assert "tokens_fresh" in body


# -------------------------------------------------------------- fresh tokens (cached re-reads left out)

def test_ledger_fresh_leaves_cache_reads_out_per_session_agent_and_day(tmp_path, east8):
    p = str(tmp_path / "usage.jsonl")
    _jsonl(p, [
        {"ts": "2026-11-20T10:00:00+00:00", "session_id": "s1", "source": "management", "uncached_input": 10, "cache_read": 100, "cache_write": 5, "output": 7},
        {"ts": "2026-11-20T17:00:00+00:00", "session_id": "s1", "source": "management", "uncached_input": 1, "cache_read": 50, "cache_write": 0, "output": 1},
        {"ts": "2026-11-21T01:00:00+00:00", "session_id": "s1", "source": "subagent:claude-code", "uncached_input": 1, "cache_read": 9, "cache_write": 3, "output": 2},
        {"session_id": "s2", "source": "subagent:codex", "uncached_input": 4, "cache_read": 40, "cache_write": 0, "output": 4},
        {"session_id": "s3", "source": "weird", "uncached_input": 4},
    ])
    assert tok.read_ledger(p) == {"s1": {"orbital": 174, "claude-code": 15}, "s2": {"codex": 48}}
    assert tok.read_ledger_fresh(p) == {"s1": {"orbital": 24, "claude-code": 6}, "s2": {"codex": 8}}
    assert tok.read_ledger_fresh_days(p) == {"s1": {"orbital": {"2026-11-20": 22, "2026-11-21": 2},
                                                    "claude-code": {"2026-11-21": 6}},
                                             "s2": {"codex": {None: 8}}}
    # the totals are unchanged by the fresh channel, and read incrementally alike
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"session_id": "s2", "source": "subagent:codex", "uncached_input": 1,
                             "cache_read": 1000, "cache_write": 0, "output": 0}) + "\n")
    assert tok.read_ledger(p)["s2"] == {"codex": 1049}
    assert tok.read_ledger_fresh(p)["s2"] == {"codex": 9}


def _claude_usage(mid, *, inp, write, read, out, ts="2026-11-20T10:00:00Z"):
    return {"type": "assistant", "timestamp": ts,
            "message": {"id": mid, "usage": {"input_tokens": inp, "cache_creation_input_tokens": write,
                                             "cache_read_input_tokens": read, "output_tokens": out}}}


def test_claude_fresh_leaves_cache_reads_out_and_counts_a_reply_once(tmp_path, east8):
    folder = tmp_path / "proj"
    a, b = str(folder / "a.jsonl"), str(folder / "b.jsonl")
    _jsonl(a, [
        # the same reply written twice (streamed): the larger total is kept, and its fresh figure
        _claude_usage("m1", inp=3, write=10, read=1000, out=1, ts="2026-11-20T10:00:00Z"),
        _claude_usage("m1", inp=3, write=10, read=1000, out=40, ts="2026-11-20T10:00:05Z"),
        _claude_usage("m2", inp=2, write=0, read=2000, out=5, ts="2026-11-22T10:00:00Z"),
    ])
    # b resumed a: it copies m1 (counted in a) and adds m3
    _jsonl(b, [_claude_usage("m1", inp=3, write=10, read=1000, out=40, ts="2026-11-25T10:00:00Z"),
               _claude_usage("m3", inp=7, write=20, read=500, out=3, ts="2026-11-25T10:01:00Z")])
    _jsonl(str(folder / "a" / "subagents" / "x.jsonl"), [_claude_usage("m9", inp=1, write=2, read=300, out=1, ts="2026-11-22T20:00:00Z")])
    tokens, days, fresh, fresh_days = tok.native_usage_all([("claude-code", a), ("claude-code", b), ("pi", "/x.jsonl")])
    assert tokens[a] == 1053 + 2007 + 304 and tokens[b] == 530
    assert fresh[a] == 53 + 7 + 4 and fresh[b] == 30
    assert fresh_days[a] == {"2026-11-20": 53, "2026-11-22": 7, "2026-11-23": 4}
    assert fresh_days[b] == {"2026-11-25": 30}
    assert fresh["/x.jsonl"] is None and fresh_days["/x.jsonl"] == {}
    for p in (a, b):
        assert sum(fresh_days[p].values()) == fresh[p] <= tokens[p]
        assert all(fresh_days[p][d] <= days[p][d] for d in fresh_days[p])
    # the old entry points still answer the totals alone
    assert tok.native_usage([("claude-code", a), ("claude-code", b)]) == (
        {a: tokens[a], b: tokens[b]}, {a: days[a], b: days[b]})


def test_codex_fresh_is_total_minus_cached_for_records_and_token_counts(tmp_path, east8):
    records = str(tmp_path / "r1.jsonl")
    _jsonl(records, [
        {"type": "session_meta", "payload": {"id": "t1"}},
        {"timestamp": "2026-11-20T10:00:00Z", "type": "token_usage_record",
         "payload": {"response_id": "r1", "usage": {"input_tokens": 45, "cached_input_tokens": 30, "output_tokens": 5, "total_tokens": 50}}},
        # r1 again, larger: kept, its own fresh figure
        {"timestamp": "2026-11-20T10:00:01Z", "type": "token_usage_record",
         "payload": {"response_id": "r1", "usage": {"input_tokens": 50, "cached_input_tokens": 30, "output_tokens": 10, "total_tokens": 60}}},
        # no cached field: counts 0
        {"timestamp": "2026-11-21T10:00:00Z", "type": "token_usage_record",
         "payload": {"response_id": "r2", "usage": {"total_tokens": 70}}},
        # a token_count after a record is ignored, as for the totals
        {"timestamp": "2026-11-21T10:00:02Z", "type": "event_msg", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"total_tokens": 999, "cached_input_tokens": 1}, "last_token_usage": {"total_tokens": 999, "cached_input_tokens": 1}}}},
    ])
    counts = str(tmp_path / "r2.jsonl")
    _jsonl(counts, [
        {"type": "session_meta", "payload": {"id": "t2"}},
        {"timestamp": "2026-11-23T10:05:00Z", "type": "event_msg", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"total_tokens": 700, "cached_input_tokens": 500},
            "last_token_usage": {"total_tokens": 700, "cached_input_tokens": 500}}}},
        # the same total again: not counted twice
        {"timestamp": "2026-11-23T10:05:01Z", "type": "event_msg", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"total_tokens": 700, "cached_input_tokens": 500},
            "last_token_usage": {"total_tokens": 700, "cached_input_tokens": 500}}}},
        {"timestamp": "2026-11-24T18:00:00Z", "type": "event_msg", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"total_tokens": 1000, "cached_input_tokens": 750},
            "last_token_usage": {"total_tokens": 300, "cached_input_tokens": 250}}}},
        # a cached figure above the total never makes a negative
        {"timestamp": "2026-11-24T19:00:00Z", "type": "event_msg", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"total_tokens": 1010}, "last_token_usage": {"total_tokens": 10, "cached_input_tokens": 50}}}},
    ])
    r1, r2 = tok.read_codex(records), tok.read_codex(counts)
    assert r1["tokens"] == 130 and r1["fresh"] == 30 + 70
    assert r1["fresh_days"] == {"2026-11-20": 30, "2026-11-21": 70}
    assert r2["tokens"] == 1010 and r2["fresh"] == 200 + 50 + 0
    assert r2["fresh_days"] == {"2026-11-23": 200, "2026-11-25": 50}
    tokens, days, fresh, fresh_days = tok.native_usage_all([("codex", records), ("codex", counts)])
    assert fresh == {records: 100, counts: 250} and fresh_days[counts] == r2["fresh_days"]
    none = str(tmp_path / "r3.jsonl")
    _jsonl(none, [{"type": "session_meta", "payload": {"id": "t3"}}])
    assert tok.native_usage_all([("codex", none)])[2] == {none: None}


def _fresh_case(ws):
    """Ledger rows of a listed session, a worker thread, an imported session
    whose transcript stands, one whose ledger stands, and rows of no listed
    session."""
    entries = [
        _entry("o1", at="2026-11-26T10:00:00+00:00"),
        _entry("imp_codex_x", at="2026-11-28T10:00:00+00:00", imported={"agent": "codex", "native_id": "x-native"}),
        _entry("imp_claude-code_y", at="2026-11-27T10:00:00+00:00", imported={"agent": "claude-code", "native_id": "y-native"}),
        _entry("run1", trigger="schedule"),
    ]
    ledger = {"o1": {"orbital": 1000}, "t-claude": {"claude-code": 400}, "x-native": {"codex": 120},
              "imp_codex_x": {"orbital": 50}, "y-native": {"claude-code": 900}, "run1": {"orbital": 70},
              "gone": {"orbital": 30}}
    ledger_fresh = {"o1": {"orbital": 100}, "t-claude": {"claude-code": 40}, "x-native": {"codex": 20},
                    "imp_codex_x": {"orbital": 5}, "y-native": {"claude-code": 90}, "run1": {"orbital": 7},
                    "gone": {"orbital": 3}}
    ledger_days = {"o1": {"orbital": {"2026-11-20": 600, None: 400}}, "t-claude": {"claude-code": {"2026-11-25": 400}},
                   "x-native": {"codex": {"2026-11-28": 120}}, "imp_codex_x": {"orbital": {"2026-11-28": 50}},
                   "y-native": {"claude-code": {"2026-11-27": 900}}, "run1": {"orbital": {"2026-11-29": 70}},
                   "gone": {"orbital": {None: 30}}}
    ledger_fresh_days = {"o1": {"orbital": {"2026-11-20": 60, None: 40}}, "t-claude": {"claude-code": {"2026-11-25": 40}},
                         "x-native": {"codex": {"2026-11-28": 20}}, "imp_codex_x": {"orbital": {"2026-11-28": 5}},
                         "y-native": {"claude-code": {"2026-11-27": 90}}, "run1": {"orbital": {"2026-11-29": 7}},
                         "gone": {"orbital": {None: 3}}}
    # x's transcript (3000) holds more than its ledger rows: it stands. y's (500) holds less: the ledger stands.
    native = {"/n/x.jsonl": 3000, "/n/y.jsonl": 500}
    native_fresh = {"/n/x.jsonl": 200, "/n/y.jsonl": 9}
    native_days = {"/n/x.jsonl": {"2026-11-22": 2000, "2026-11-23": 1000}, "/n/y.jsonl": {"2026-11-27": 500}}
    native_fresh_days = {"/n/x.jsonl": {"2026-11-22": 150, "2026-11-23": 50}, "/n/y.jsonl": {"2026-11-27": 9}}
    return dict(workspace=ws, entries=entries, ledger=ledger, ledger_days=ledger_days,
                ledger_fresh=ledger_fresh, ledger_fresh_days=ledger_fresh_days,
                native=native, native_days=native_days, native_fresh=native_fresh, native_fresh_days=native_fresh_days,
                native_paths={"imp_codex_x": "/n/x.jsonl", "imp_claude-code_y": "/n/y.jsonl"},
                native_written={}, versions=[], unfinished={}, today="2026-11-29",
                threads={"t-claude": ["o1"]})


def test_build_fresh_follows_the_same_rows_as_the_total(tmp_path):
    ws = str(tmp_path)
    out = page.build(**_fresh_case(ws), mem=_mem(ws))
    by = {s["id"]: s for s in out["sessions"]}
    # the totals keep their meaning (cache reads included)
    assert by["o1"]["tokens"] == 1400 and by["imp_codex_x"]["tokens"] == 3050 and by["imp_claude-code_y"]["tokens"] == 900
    assert out["tokens"] == 1400 + 3050 + 900 + 70 + 30
    # fresh: the same choices: x's transcript (not its ledger rows), y's ledger (not its transcript)
    assert out["tokens_fresh"] == (100 + 40) + (200 + 5) + 90 + 7 + 3
    series = out["tokens_by_day"]
    assert all("fresh" in d for d in series)
    assert sum(d["tokens"] for d in series) == out["tokens"]
    assert sum(d["fresh"] for d in series) == out["tokens_fresh"]
    assert all(0 <= d["fresh"] <= d["tokens"] for d in series)
    f = {d["day"]: d["fresh"] for d in series}
    assert f["2026-11-20"] == 60 and f["2026-11-26"] == 40          # o1's undated fresh: its last activity day, like its total
    assert f["2026-11-22"] == 150 and f["2026-11-23"] == 50          # x on its transcript's days
    assert f["2026-11-25"] == 40 and f["2026-11-27"] == 90 and f["2026-11-28"] == 5
    assert f["2026-11-29"] == 7 + 3                                  # the run's row; "gone" undated: today
    assert f["2026-11-21"] == 0
    # what the page did not change: per-session and per-agent totals
    assert out["by_agent"]["codex"]["tokens"] == 3000 and out["by_agent"]["claude-code"]["tokens"] == 1300
    assert "tokens_fresh" not in by["o1"]


def test_build_with_no_fresh_data_still_answers_fresh_figures(tmp_path):
    """A caller that passes no fresh rows: every row's fresh figure is 0, the
    totals unchanged, and both fields are there (null only with no total)."""
    ws = str(tmp_path)
    out = page.build(workspace=ws, entries=[_entry("o1", at="2026-11-27T10:00:00+00:00")], ledger={"o1": {"orbital": 50}},
                     native={}, native_paths={}, native_written={}, versions=[], mem=_mem(ws), unfinished={},
                     today="2026-11-28")
    assert out["tokens"] == 50 and out["tokens_fresh"] == 0
    assert out["tokens_by_day"] == [{"day": "2026-11-27", "tokens": 50, "fresh": 0},
                                    {"day": "2026-11-28", "tokens": 0, "fresh": 0}]


def test_project_context_fresh_from_disk(tmp_path, monkeypatch, east8):
    """Ledger rows and an imported Codex rollout: the fresh figure leaves the
    cached re-reads out of both, and its days sum to it."""
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    home = tmp_path / "home"
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    monkeypatch.setenv("ORBITAL_CODEX_HOME", str(home / ".codex"))
    monkeypatch.setattr(tok, "today", lambda: "2026-11-29")
    _jsonl(os.path.join(ws, "orbital", "ledger", "usage.jsonl"), [
        {"ts": "2026-11-28T17:00:00+00:00", "session_id": "s1", "source": "management", "uncached_input": 5, "cache_read": 500, "cache_write": 2, "output": 5},
    ])
    tid = "019a0000-0000-7000-8000-000000000003"
    rollout = str(home / ".codex" / "sessions" / "2026" / "11" / "20" / f"rollout-2026-11-20T10-00-00-{tid}.jsonl")
    _jsonl(rollout, [
        {"timestamp": "2026-11-20T10:00:00Z", "type": "session_meta", "payload": {"id": tid, "cwd": ws, "originator": "codex_cli_rs"}},
        {"timestamp": "2026-11-20T10:00:00Z", "type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix the page"}]}},
        {"timestamp": "2026-11-20T10:05:00Z", "type": "event_msg", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"total_tokens": 700, "cached_input_tokens": 600},
            "last_token_usage": {"total_tokens": 700, "cached_input_tokens": 600}}}},
    ])
    entries = [_entry("s1", at="2026-11-28T17:00:00+00:00"),
               _entry("imp_codex_019a00000000", at="2026-11-20T10:05:00+00:00",
                      imported={"agent": "codex", "native_id": tid, "materialized": False})]
    before = _snapshot(ws)
    out = page.project_context({"project_id": "p1", "name": "P", "workspace": ws}, entries, scanner=None, left_off=None)
    assert _snapshot(ws) == before
    assert out["tokens"] == 512 + 700 and out["tokens_fresh"] == 12 + 100
    f = {d["day"]: d["fresh"] for d in out["tokens_by_day"]}
    assert f["2026-11-20"] == 100 and f["2026-11-29"] == 12
    assert sum(f.values()) == out["tokens_fresh"]


def test_short_path_names_home_as_tilde():
    home = os.path.join(os.sep, "Users", "me")
    assert page.short_path(os.path.join(home, "work", "site"), home) == "~" + os.sep + os.path.join("work", "site")
    assert page.short_path(os.path.join(os.sep, "srv", "site"), home) == os.path.join(os.sep, "srv", "site")
    assert page.short_path(os.path.join(os.sep, "Users", "meme"), home) == os.path.join(os.sep, "Users", "meme")
