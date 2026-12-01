# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The project page's data is one shape for both backends (the app's
``GET /api/v2/projects/{id}/context`` and the Orbit plugin's project route).
The shape is the shared page's ``sample.json`` (web/src/vendor/project-page/,
synced from the plugin); ``check_shape.py`` beside it compares an answer with
it. A field the app adds that the sample lacks fails here until the sample
(and so the plugin) follows; a field the sample gains fails here until the
app answers it."""

from __future__ import annotations

import importlib.util
import json
import os

import pytest

from agent_os.context_page import artifacts as art
from agent_os.context_page import page
from agent_os.context_page import tokens as tok

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHARED = os.path.join(ROOT, "web", "src", "vendor", "project-page")

# What the app answers beyond the shared shape; only the app reads these.
EXTRAS = {
    "sessions[].agents", "sessions[].token_agents", "sessions[].imported", "sessions[].cause", "sessions[].resets_at",
    "memory.files[].writers", "memory.files[].you", "memory.files[].last",
    # the route's mark: a stored answer served at once while a fresh one is built
    "stale",
}


def _checker():
    spec = importlib.util.spec_from_file_location("project_page_check_shape", os.path.join(SHARED, "check_shape.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(r) for r in rows) + "\n")


def _entry(sid, at, **kw):
    return {"session_id": sid, "session_uuid": sid, "last_activity_at": at, "pinned_target": None,
            "trigger_type": None, "origin": None, "name": sid, **kw}


@pytest.fixture
def rich(tmp_path, monkeypatch):
    """A project with sessions, tokens on two days, artifacts by two agents, all four memory files and an imported
    Codex session (its transcript's tokens and days)."""
    ws = str(tmp_path / "ws")
    home = tmp_path / "home"
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    monkeypatch.setenv("ORBITAL_CODEX_HOME", str(home / ".codex"))
    monkeypatch.setattr(tok, "today", lambda: "2026-11-29")
    _write(os.path.join(ws, "site", "index.html"), "<p>x</p>")
    _write(os.path.join(ws, "docs", "a.md"), "# a")
    _write(os.path.join(ws, "orbital", "instructions", "project_goals.md"), "Ship the new site.\n")
    _write(os.path.join(ws, "orbital", "PROJECT_STATE.md"), "## Now\n- Copy is final\n")
    _write(os.path.join(ws, "orbital", "DECISIONS.md"),
           "## Product\n- Ship first\n  <!--mem id:d1 created:2026-11-20 touched:2026-11-21 by:claude-code-->\n")
    _write(os.path.join(ws, "orbital", "LESSONS.md"), "- Read incrementally\n  <!--mem id:l1 created:2026-11-23 touched:2026-11-23-->\n")
    _jsonl(os.path.join(ws, "orbital", "ledger", "usage.jsonl"), [
        {"ts": "2026-11-28T09:00:00+00:00", "session_id": "o1", "source": "management", "uncached_input": 100, "cache_read": 50, "cache_write": 0, "output": 5},
        {"ts": "2026-11-29T09:00:00+00:00", "session_id": "o1", "source": "management", "uncached_input": 10, "cache_read": 0, "cache_write": 0, "output": 1},
    ])
    _jsonl(art.versions_path(ws), [
        {"v": 1, "ts": "2026-11-25T10:00:00+00:00", "path": "site/index.html", "sha": "x", "kind": "create",
         "attrib": {"kind": "tool", "sessions": [{"session_id": "o1", "agents": ["orbital"]}]}},
        {"v": 1, "ts": "2026-11-26T10:00:00+00:00", "path": "docs/a.md", "sha": "y", "kind": "create",
         "attrib": {"kind": "tool", "sessions": [{"session_id": "c1", "agents": ["claude-code"]}]}},
    ])
    tid = "019a0000-0000-7000-8000-000000000002"
    _jsonl(str(home / ".codex" / "sessions" / "2026" / "11" / "20" / f"rollout-2026-11-20T10-00-00-{tid}.jsonl"), [
        {"timestamp": "2026-11-20T10:00:00Z", "type": "session_meta", "payload": {"id": tid, "cwd": ws, "originator": "codex_cli_rs"}},
        {"timestamp": "2026-11-20T10:00:00Z", "type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix"}]}},
        {"timestamp": "2026-11-20T10:05:00Z", "type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"total_tokens": 700}, "last_token_usage": {"total_tokens": 700}}}},
    ])
    entries = [_entry("o1", "2026-11-29T09:00:00+00:00"), _entry("c1", "2026-11-26T10:00:00+00:00", pinned_target="claude-code"),
               _entry("imp_codex_019a00000000", "2026-11-20T10:05:00+00:00",
                      imported={"agent": "codex", "native_id": tid, "materialized": False})]
    left_off = {"unfinished": [{"session_id": "c1", "cause": "usage_limit", "resets_at": None}]}
    return page.project_context({"project_id": "p1", "name": "P", "workspace": ws}, entries, scanner=None, left_off=left_off)


def test_the_answer_has_the_shared_shape(rich):
    # every list the sample describes has rows here, so every level is compared
    assert rich["sessions"] and rich["artifacts"] and rich["tokens_by_day"] and rich["by_agent"]
    assert any(f["entries"] for f in rich["memory"]["files"])
    assert _checker().problems(json.loads(json.dumps(rich)), EXTRAS) == []


def test_the_app_answers_the_fresh_figures(rich):
    """Optional in the shared shape (the plugin does not split its figures);
    the app always answers them: the headline without cached re-reads, and
    each day's share of it."""
    assert isinstance(rich["tokens_fresh"], int) and rich["tokens_fresh"] < rich["tokens"]
    # o1's ledger rows: 100 + 5 + 10 + 1 fresh (50 cached re-read left out); the Codex rollout has no cached field
    assert rich["tokens_fresh"] == 116 + 700 and rich["tokens"] == 166 + 700
    assert all(isinstance(d.get("fresh"), int) and 0 <= d["fresh"] <= d["tokens"] for d in rich["tokens_by_day"])
    assert sum(d["fresh"] for d in rich["tokens_by_day"]) == rich["tokens_fresh"]
    check = _checker()
    out = json.loads(json.dumps(rich))
    out["tokens_fresh"] = "816"
    assert any(p.startswith("tokens_fresh:") for p in check.problems(out, EXTRAS))


def test_a_stored_answer_served_stale_has_the_shared_shape(rich, tmp_path, monkeypatch):
    from agent_os.api.routes import context_page as route
    monkeypatch.setattr(route, "_data_dir", str(tmp_path / "data"))
    route._store("p1", rich)
    stored = route._stored("p1")
    assert stored == json.loads(json.dumps(rich))
    assert _checker().problems({**stored, "stale": True}, EXTRAS) == []


def test_an_empty_project_and_a_missing_folder_have_the_shared_shape(tmp_path):
    check = _checker()
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    for workspace in (ws, str(tmp_path / "gone")):
        out = page.project_context({"project_id": "p1", "name": "P", "workspace": workspace}, [])
        assert check.problems(json.loads(json.dumps(out)), EXTRAS) == []


def test_a_field_outside_the_shape_is_caught(rich):
    """The check is real: a key the sample lacks, a missing one, a wrong type, an unexpected null."""
    check = _checker()
    out = json.loads(json.dumps(rich))
    out["sessions"][0]["new_field"] = 1
    assert any("sessions[].new_field" in p for p in check.problems(out, EXTRAS))
    out = json.loads(json.dumps(rich))
    del out["learnings"]
    assert any(p.startswith("learnings: missing") for p in check.problems(out, EXTRAS))
    out = json.loads(json.dumps(rich))
    out["artifacts"][0]["edits"] = "3"
    assert any(p.startswith("artifacts[].edits:") for p in check.problems(out, EXTRAS))
    out = json.loads(json.dumps(rich))
    out["project"]["name"] = None
    assert any(p.startswith("project.name: null") for p in check.problems(out, EXTRAS))
    out = json.loads(json.dumps(rich))
    del out["tokens_by_day"]                       # optional: the plugin leaves it out
    assert check.problems(out, EXTRAS) == []
