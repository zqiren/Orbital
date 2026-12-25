# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""2026-12-23: first run imports the projects the user already made in their
agents. The two readers (Codex, Claude Cowork), what happens when their
private files are not what we know, the rows they become, and the names the
created projects get. Everything runs on a staged home."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api.routes import agents_v2
from agent_os.api.routes import onboarding as routes
from agent_os.daemon_v2.project_store import ProjectStore
from agent_os.onboarding import native_projects as native_mod
from agent_os.onboarding.history import HistoryScanner, clear_git_cache
from agent_os.onboarding.history_paths import HistoryEnv
from agent_os.onboarding.import_scanner import apply_default_ticks, scan_importable_projects
from agent_os.onboarding.native_projects import native_projects
from agent_os.onboarding.sources import claude_code


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    (h / ".codex").mkdir(parents=True)
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(h))
    monkeypatch.delenv("ORBITAL_CODEX_HOME", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(native_mod.sys, "platform", "darwin")
    clear_git_cache()
    return h


def _dir(home, rel) -> str:
    p = home / rel
    p.mkdir(parents=True, exist_ok=True)
    return str(p)


def codex_db(home, projects, *, threads=(), wal=False):
    """``projects``: ``(name, [paths])`` in the user's order (stored in the
    reverse one, so the order can only come from ``position``)."""
    con = sqlite3.connect(home / ".codex" / "state_5.sqlite")
    if wal:
        con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, metadata TEXT NOT NULL"
                " DEFAULT '{}', position INTEGER NOT NULL, created_at_ms INTEGER NOT NULL,"
                " updated_at_ms INTEGER NOT NULL)")
    con.execute("CREATE TABLE project_roots (project_id TEXT NOT NULL, position INTEGER NOT NULL,"
                " path TEXT NOT NULL, PRIMARY KEY (project_id, position))")
    con.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, cwd TEXT, updated_at INTEGER)")
    for i, (name, roots) in reversed(list(enumerate(projects))):
        con.execute("INSERT INTO projects VALUES (?,?,'{}',?,0,0)", (f"p{i}", name, i))
        for j, root in reversed(list(enumerate(roots))):
            con.execute("INSERT INTO project_roots VALUES (?,?,?)", (f"p{i}", j, root))
    for i, (cwd, ts) in enumerate(threads):
        con.execute("INSERT INTO threads VALUES (?,?,?)", (f"t{i}", cwd, ts))
    con.commit()
    con.close()


def codex_json(home, projects, order=None):
    local = {f"id{i}": {"id": f"id{i}", "name": n, "rootPaths": r} for i, (n, r) in enumerate(projects)}
    (home / ".codex" / ".codex-global-state.json").write_text(json.dumps(
        {"local-projects": local, "project-order": order if order is not None else list(local)}),
        encoding="utf-8")


def cowork(home, spaces, account="acc/org"):
    d = home / "Library/Application Support/Claude/local-agent-mode-sessions" / account
    d.mkdir(parents=True, exist_ok=True)
    (d / "spaces.json").write_text(json.dumps({"spaces": [
        {"id": str(i), "name": n, "folders": [{"path": p} for p in ps]}
        for i, (n, ps) in enumerate(spaces)]}), encoding="utf-8")


def claude_sessions(home, cwd, n, *, ts="2026-12-20T10:00:00Z"):
    slug = "".join(c if c.isalnum() else "-" for c in cwd)
    d = home / ".claude" / "projects" / slug
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        rows = [{"type": "user", "sessionId": f"{slug}{i}", "cwd": cwd, "timestamp": ts, "entrypoint": "cli",
                 "message": {"role": "user", "content": f"please change the header number {i}"}},
                {"type": "assistant", "sessionId": f"{slug}{i}", "cwd": cwd, "timestamp": ts,
                 "message": {"model": "m", "content": [{"type": "text", "text": "done"}]}}]
        (d / f"{slug}{i}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _named(home, **kw):
    return [(p.name, os.path.relpath(p.path, home).replace(os.sep, "/")) for p in native_projects(**kw)]


# ---------------------------------------------------------------------------
# Codex
# ---------------------------------------------------------------------------


def test_codex_projects_with_the_users_names_in_the_users_order(home):
    codex_db(home, [("Zebra", [_dir(home, "code/z")]), ("秋季发布会", [_dir(home, "Documents/launch")]),
                    ("alpha", [_dir(home, "code/alpha")])])
    assert _named(home) == [("Zebra", "code/z"), ("秋季发布会", "Documents/launch"), ("alpha", "code/alpha")]


@pytest.mark.parametrize("typed_first", [True, False])
def test_two_projects_on_one_folder_are_one_row_with_the_typed_name(home, typed_first):
    desk = _dir(home, "code/Interactive-desktop")
    pair = [("Interactive-desktop", [desk]), ("氛围桌面", [desk])]
    codex_db(home, [*(reversed(pair) if typed_first else pair), ("b", [_dir(home, "code/b")])])
    assert _named(home) == [("氛围桌面", "code/Interactive-desktop"), ("b", "code/b")]


def test_every_root_is_a_project_and_only_the_first_carries_the_name(home):
    codex_db(home, [("Shop", [_dir(home, "code/site"), _dir(home, "code/api")])])
    assert _named(home) == [("Shop", "code/site"), ("api", "code/api")]


def test_dead_container_and_temp_folders_are_left_out(home):
    codex_db(home, [("dead", [str(home / "gone")]), ("home", [str(home)]), ("desk", [_dir(home, "Desktop")]),
                    ("docs", [_dir(home, "Documents")]), ("dl", [_dir(home, "Downloads") + "/"]),
                    ("root", ["/"]), ("tmp", ["/tmp"]), ("lib", [_dir(home, "Library/x")]),
                    ("rel", ["code/app"]), ("", [""]), ("ok", [_dir(home, "code/ok")])])
    assert _named(home) == [("ok", "code/ok")]


def test_a_symlink_to_a_container_is_left_out(home):
    _dir(home, "Desktop")
    try:
        os.symlink(home / "Desktop", home / "link", target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks here")
    codex_db(home, [("link", [str(home / "link")])])
    assert _named(home) == []


def test_a_project_without_a_name_is_named_after_its_folder(home):
    codex_db(home, [("  ", [_dir(home, "code/app")]), ("two\nlines", [_dir(home, "code/b")])])
    assert _named(home) == [("app", "code/app"), ("two lines", "code/b")]


def test_the_json_list_is_read_when_there_is_no_database(home):
    codex_json(home, [("first", [_dir(home, "a")]), ("second", [_dir(home, "b"), _dir(home, "c")]),
                      ("unordered", [_dir(home, "d")])], order=["id1", "id0", "gone"])
    assert _named(home) == [("second", "b"), ("c", "c"), ("first", "a"), ("unordered", "d")]


def test_the_json_list_is_read_when_the_tables_are_empty_or_absent(home):
    codex_json(home, [("from json", [_dir(home, "a")])])
    codex_db(home, [])
    assert _named(home) == [("from json", "a")]
    con = sqlite3.connect(home / ".codex" / "state_5.sqlite")
    con.executescript("DROP TABLE projects; DROP TABLE project_roots;")
    con.close()
    assert _named(home) == [("from json", "a")]


def test_the_database_wins_over_the_json_list(home):
    codex_json(home, [("json", [_dir(home, "a")])])
    codex_db(home, [("db", [_dir(home, "b")])])
    assert _named(home) == [("db", "b")]


def test_the_codex_home_override_is_followed(home, tmp_path, monkeypatch):
    other = tmp_path / "elsewhere"
    (other / ".codex").mkdir(parents=True)
    codex_db(other, [("moved", [_dir(home, "a")])])
    monkeypatch.setenv("ORBITAL_CODEX_HOME", str(other / ".codex"))
    assert _named(home) == [("moved", "a")]


# ---------------------------------------------------------------------------
# Claude Cowork
# ---------------------------------------------------------------------------


def test_cowork_projects(home):
    cowork(home, [("Tax 2026", [_dir(home, "Documents/tax"), _dir(home, "Documents/receipts")]),
                  ("empty", [])])
    assert _named(home) == [("Tax 2026", "Documents/tax"), ("receipts", "Documents/receipts")]
    assert native_projects()[0].agents == ["claude-cowork"]


def test_cowork_reads_every_account_and_survives_a_bad_one(home):
    cowork(home, [("one", [_dir(home, "a")])], account="a1/o1")
    cowork(home, [("two", [_dir(home, "b")])], account="a2/o2")
    bad = home / "Library/Application Support/Claude/local-agent-mode-sessions/a3/o3"
    bad.mkdir(parents=True)
    (bad / "spaces.json").write_text('{"spaces": [{"name": "x"', encoding="utf-8")
    assert _named(home) == [("one", "a"), ("two", "b")]


def test_cowork_is_not_looked_for_off_macos(home, monkeypatch):
    cowork(home, [("one", [_dir(home, "a")])])
    monkeypatch.setattr(native_mod.sys, "platform", "win32")
    assert native_projects() == []


def test_one_folder_in_both_agents_is_one_project(home):
    a = _dir(home, "a")
    codex_db(home, [("a", [a])])
    cowork(home, [("Typed in Cowork", [a])])
    (p,) = native_projects()
    assert p.agents == ["codex", "claude-cowork"] and p.name == "Typed in Cowork"


# ---------------------------------------------------------------------------
# A private file that is not what we know: quietly the conversation folders
# ---------------------------------------------------------------------------


def _rows(home, **kw):
    rows = [c.to_dict() for c in scan_importable_projects(**kw)]
    apply_default_ticks(rows, [])
    return rows


@pytest.mark.parametrize("what", ["missing", "garbage", "truncated", "no columns", "directory", "bad json",
                                  "json list", "json shapes"])
def test_an_unknown_file_falls_back_to_conversation_folders(home, what):
    app = _dir(home, "code/app")
    claude_sessions(home, app, 3)
    db, js = home / ".codex" / "state_5.sqlite", home / ".codex" / ".codex-global-state.json"
    if what == "garbage":
        db.write_bytes(os.urandom(8192))
    elif what == "truncated":
        codex_db(home, [("x", [app])])
        db.write_bytes(db.read_bytes()[:5000])
    elif what == "no columns":
        con = sqlite3.connect(db)
        con.executescript("CREATE TABLE projects (uuid TEXT); CREATE TABLE project_roots (blob TEXT);"
                          "INSERT INTO projects VALUES ('x'); INSERT INTO project_roots VALUES ('x');")
        con.close()
    elif what == "directory":
        db.mkdir()
    elif what == "bad json":
        js.write_text("{not json", encoding="utf-8")
    elif what == "json list":
        js.write_text("[1, 2]", encoding="utf-8")
    elif what == "json shapes":
        js.write_text(json.dumps({"local-projects": {"a": 1, "b": {"rootPaths": "x"},
                                                     "c": {"name": 5, "rootPaths": [7, None, "rel"]}},
                                  "project-order": [["x"], 3, "zz"]}), encoding="utf-8")
    assert native_projects() == []
    (row,) = _rows(home)
    # ... and with no list at all, the three-folder rule applies.
    assert (row["name"], row["group"], row["native"], row["preticked"]) == ("app", "claude-code", False, True)


def test_a_locked_database_never_blocks_the_first_run(home):
    import time
    app = _dir(home, "code/app")
    claude_sessions(home, app, 3)
    codex_db(home, [("x", [app])], wal=False)
    con = sqlite3.connect(home / ".codex" / "state_5.sqlite", isolation_level=None)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA locking_mode=EXCLUSIVE")
    con.execute("BEGIN EXCLUSIVE")
    con.execute("UPDATE projects SET name = 'y'")
    try:
        t0 = time.monotonic()
        assert native_projects() == []
        assert time.monotonic() - t0 < 5
        assert [r["group"] for r in _rows(home)] == ["claude-code"]
    finally:
        con.close()


def test_reading_leaves_no_trace_in_the_codex_home(home):
    """SQLite's ``mode=ro`` alone creates -wal/-shm beside a closed WAL
    database (Codex's is one)."""
    codex_db(home, [("x", [_dir(home, "a")])], threads=[(_dir(home, "a"), 1)], wal=True)
    before = {e.name: (e.stat().st_mtime_ns, e.stat().st_size) for e in os.scandir(home / ".codex")}
    assert list(before) == ["state_5.sqlite"]
    assert _rows(home)[0]["name"] == "x"
    assert {e.name: (e.stat().st_mtime_ns, e.stat().st_size) for e in os.scandir(home / ".codex")} == before


def test_a_database_codex_has_open_is_read_through_its_wal(home):
    codex_db(home, [("old", [_dir(home, "a")])], wal=True)
    con = sqlite3.connect(home / ".codex" / "state_5.sqlite")
    con.execute("UPDATE projects SET name = 'renamed just now'")
    con.commit()
    try:
        assert (home / ".codex" / "state_5.sqlite-wal").exists()
        assert _named(home) == [("renamed just now", "a")]
    finally:
        con.close()


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------


def test_native_first_then_conversation_folders_by_activity(home):
    shared, other, tiny, old = (_dir(home, f"code/{n}") for n in ("shared", "other", "tiny", "old"))
    codex_db(home, [("Second", [_dir(home, "code/quiet")]), ("Shared!", [shared])],
             threads=[(shared, 1_790_000_000), (_dir(home, "code/unlisted"), 1_790_000_000)] * 1)
    cowork(home, [("Cowork", [_dir(home, "Documents/cw")])])
    claude_sessions(home, shared, 4)
    claude_sessions(home, other, 3)
    claude_sessions(home, tiny, 2)
    claude_sessions(home, old, 5)
    slug = "".join(c if c.isalnum() else "-" for c in old)
    for f in (home / ".claude" / "projects" / slug).iterdir():
        os.utime(f, (1_600_000_000, 1_600_000_000))
    rows = _rows(home, existing_workspaces=[_dir(home, "code/quiet")])
    assert [(r["name"], r["group"], r["preticked"]) for r in rows[:3]] == [
        ("Second", "codex", False),  # already a project
        ("Shared!", "codex", True), ("Cowork", "claude-cowork", True)]
    assert rows[0]["already_imported"] is True
    # What the conversations say stays on the row: the other agents' logos.
    assert rows[1]["by_agent"] == {"claude-code": 4, "codex": 1} and rows[1]["last_activity"]
    assert rows[2]["native_in"] == ["claude-cowork"] and rows[2]["by_agent"] == {}
    rest = {r["name"]: r for r in rows[3:]}
    assert {n: r["group"] for n, r in rest.items()} == {
        "other": "claude-code", "old": "claude-code", "tiny": "other", "unlisted": "other"}
    assert not any(r["preticked"] for r in rest.values())
    assert [r["name"] for r in rows[3:] if r["group"] == "claude-code"] == ["other", "old"]


def test_a_native_project_inside_a_repo_is_not_folded_and_keeps_its_conversations(home):
    repo = _dir(home, "code/mono")
    subprocess.run(["git", "init", "-q", repo], check=True)
    clear_git_cache()
    sub = _dir(home, "code/mono/apps/shop")
    codex_db(home, [("The shop", [sub])])
    claude_sessions(home, _dir(home, "code/mono/apps/shop/src"), 3)
    claude_sessions(home, repo, 4)
    for ready in (False, True):
        if ready:
            scanner = HistoryScanner(None, home=str(home), sources=[claude_code.SOURCE],
                                     env=HistoryEnv.for_home(str(home)))
            scanner.start()
            assert scanner.wait(10)
            from agent_os.onboarding.import_scanner import candidates_from_analysis
            rows = [c.to_dict() for c in candidates_from_analysis(
                scanner.analysis(), native=native_projects())]
            apply_default_ticks(rows, [])
        else:
            rows = _rows(home)
        assert [(r["name"], r["path"], r["session_count"], r["group"]) for r in rows] == [
            ("The shop", sub, 3, "codex"), ("mono", repo, 4, "claude-code")], ready


def test_a_repo_whose_conversations_all_belong_to_the_native_project_is_not_a_row(home):
    subprocess.run(["git", "init", "-q", _dir(home, "code/mono")], check=True)
    clear_git_cache()
    sub = _dir(home, "code/mono/shop")
    codex_db(home, [("shop", [sub])], threads=[(sub, 1_790_000_000)])
    assert [r["path"] for r in _rows(home)] == [sub]


def test_a_native_umbrella_folder_does_not_swallow_the_repos_in_it(home):
    app = _dir(home, "work/app")
    subprocess.run(["git", "init", "-q", app], check=True)
    clear_git_cache()
    codex_db(home, [("Work", [_dir(home, "work")])])
    claude_sessions(home, app, 3)
    assert [(r["name"], r["group"]) for r in _rows(home)] == [("Work", "codex"), ("app", "claude-code")]


# ---------------------------------------------------------------------------
# The routes: the list, then the created projects' names
# ---------------------------------------------------------------------------


@pytest.fixture
def api(home, tmp_path):
    store = ProjectStore(str(tmp_path / "data"))
    agents_v2.configure(project_store=store, agent_manager=MagicMock(), ws_manager=MagicMock(),
                        settings_store=SimpleNamespace(get=lambda: SimpleNamespace(sub_agents_hidden=[])))
    scanner = HistoryScanner(str(tmp_path / "data"), home=str(home), sources=[claude_code.SOURCE],
                             env=HistoryEnv.for_home(str(home)))
    routes.configure(project_store=store, scanner=scanner)
    app = FastAPI()
    app.include_router(routes.router)
    yield SimpleNamespace(client=TestClient(app), store=store, scanner=scanner)
    routes.configure()


def _list(api):
    api.scanner.start()
    assert api.scanner.wait(10)
    body = api.client.get("/api/v2/onboarding/importable-projects").json()
    assert body["status"] == "ready"
    return body["candidates"]


def test_the_created_project_has_the_name_the_user_gave_it(home, api):
    desk = _dir(home, "code/Interactive-desktop")
    codex_db(home, [("氛围桌面", [desk]), ("Shop", [_dir(home, "code/site"), _dir(home, "code/api")])])
    claude_sessions(home, desk, 1)
    plain = _dir(home, "code/plain")
    claude_sessions(home, plain, 3)
    rows = _list(api)
    ticked = [r["path"] for r in rows if r["preticked"]]
    # Paths only, as every client sends them.
    out = api.client.post("/api/v2/onboarding/import", json={"folders": [*ticked, plain]}).json()
    assert [c["name"] for c in out["created"]] == ["氛围桌面", "Shop", "api", "plain"]
    assert [api.store.get_project(c["project_id"])["name"] for c in out["created"]] == [
        "氛围桌面", "Shop", "api", "plain"]
    assert [r["name"] for r in rows if r["preticked"]] == ["氛围桌面", "Shop", "api"]


def test_two_native_projects_with_one_name_both_come_in(home, api):
    codex_db(home, [("Site", [_dir(home, "a")]), ("Site", [_dir(home, "b")])])
    out = api.client.post("/api/v2/onboarding/import",
                          json={"folders": [str(home / "a"), str(home / "b")]}).json()
    assert [c["name"] for c in out["created"]] == ["Site", "Site-2"]


def test_an_unreadable_list_at_import_still_imports(home, api, monkeypatch):
    monkeypatch.setattr(native_mod, "_codex", MagicMock(side_effect=RuntimeError("boom")))
    out = api.client.post("/api/v2/onboarding/import", json={"folders": [_dir(home, "a")]}).json()
    assert [c["name"] for c in out["created"]] == ["a"]


def test_the_disk_is_not_walked_for_git_repos(home, api):
    subprocess.run(["git", "init", "-q", _dir(home, "code/never-opened")], check=True)
    assert _list(api) == []
