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
    out = page.build(workspace=ws, entries=entries, ledger=ledger,
                     native={"/n/x.jsonl": 300}, native_paths={"imp_codex_x": "/n/x.jsonl"},
                     native_written={}, versions=versions, mem=_mem(ws),
                     unfinished={"c1": {"cause": "usage_limit", "resets_at": None}})
    by = {s["id"]: s for s in out["sessions"]}
    assert set(by) == {"o1", "c1", "k1", "imp_codex_x"}
    assert by["o1"]["tokens"] == 140
    assert by["c1"]["tokens"] == 60 and by["c1"]["unfinished"] and by["c1"]["cause"] == "usage_limit"
    assert by["k1"]["tokens"] is None                       # no record: no figure
    # imported: its transcript's own tokens, not the same agent's ledger rows on top
    assert by["imp_codex_x"]["tokens"] == 300 + 5
    assert out["tokens"] == 140 + 60 + 305
    ba = out["by_agent"]
    assert ba["orbital"]["sessions"] == 2                   # o1 and the imported one (manager rows)
    assert ba["claude-code"]["sessions"] == 2               # c1, and o1 (it worked there)
    assert ba["kimi-code"]["sessions"] == 1 and ba["kimi-code"]["tokens"] is None
    assert ba["codex"]["sessions"] == 1 and ba["codex"]["tokens"] == 300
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


def test_project_context_of_a_missing_folder(tmp_path):
    out = page.project_context({"project_id": "p1", "name": "P", "workspace": str(tmp_path / "gone")},
                               [_entry("s1")])
    assert out["project"]["exists"] is False
    assert out["sessions"] == [] and out["tokens"] is None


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

    route.configure(Store(), Manager())
    app = FastAPI()
    app.include_router(route.router)
    client = TestClient(app)
    r = client.get("/api/v2/projects/p1/context")
    assert r.status_code == 200
    body = r.json()
    assert [s["id"] for s in body["sessions"]] == ["s1"]
    assert body["tokens"] is None
    assert client.get("/api/v2/projects/nope/context").status_code == 404


def test_short_path_names_home_as_tilde():
    home = os.path.join(os.sep, "Users", "me")
    assert page.short_path(os.path.join(home, "work", "site"), home) == "~" + os.sep + os.path.join("work", "site")
    assert page.short_path(os.path.join(os.sep, "srv", "site"), home) == os.path.join(os.sep, "srv", "site")
    assert page.short_path(os.path.join(os.sep, "Users", "meme"), home) == os.path.join(os.sep, "Users", "meme")
