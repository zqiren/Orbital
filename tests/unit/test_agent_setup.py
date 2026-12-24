# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The install command run by the user's own agent (install.sh / install.ps1
with ``--project``).

The agent runs the pasted line; Orbital is installed and started with its
window held back; the command prints what Orbital found (agents, the
projects Welcome would bring in by default, numbered) and the follow-up
lines. The agent asks the user once and runs one line; the chosen projects
come in through Welcome's own import, the agent's folder always, past
Welcome, and the window comes forward on that folder.

* ``agent_os.onboarding.agent_setup``: the default list (Welcome's
  pre-ticks), its stable numbers, the answer, the words.
* ``POST /api/v2/onboarding/agent-setup`` (the report; Orbital already set
  up: the folder at once) and ``…/agent-setup/import`` (the answer).
* ``agent_os.desktop.open_project``: the hold file the script leaves, the
  window hook, and ``Reveal`` (a held window is reloaded on the project
  before it is shown).
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

from agent_os.desktop import open_project
from agent_os.onboarding import agent_setup as setup
from tests.unit.keyless_harness import agent_status, build_client, default_statuses


def _slashes(text: str) -> str:
    """The report prints paths with the OS separator (``~\\code\\site`` on
    Windows); the expectations below are written with ``/``."""
    return text.replace("\\", "/")


# ---------------------------------------------------------------------------
# The list, its numbers, the answer
# ---------------------------------------------------------------------------


def _recent() -> str:
    from datetime import datetime, timedelta, timezone
    return (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()


def _cand(path, name=None, *, minor=False, imported=False):
    """A project from an agent's own list; ``minor``: a folder known from one
    or two conversations only."""
    return {"native": not minor, "native_in": [] if minor else ["codex"],
            "path": path, "name": name or os.path.basename(path), "minor": minor,
            "already_imported": imported, "source": "claude-code", "session_count": 5,
            "last_activity": _recent()}


def _group(gid, folder):
    return {"id": gid, "suggested_folder": folder, "session_count": 3, "by_agent": {"codex": 3},
            "reasons": [], "members": [], "last_activity": _recent()}


def _ticked(data: dict) -> dict:
    """The payload as the route sends it: with the default ticks applied."""
    from agent_os.onboarding.import_scanner import apply_default_ticks
    apply_default_ticks(data["candidates"], data["groups"])
    return data


def test_default_rows_are_what_welcome_pre_ticks_minus_the_agents_folder():
    data = {"candidates": [
        _cand("/u/code/a"), _cand("/u/code/here"), _cand("/u/code/small", minor=True),
        _cand("/u/code/old", imported=True), _cand("/u/code/b"),
    ], "groups": [_group("grp_1", "/u/decks"), _group("grp_2", None), _group("grp_3", "/u/code/a")]}
    rows, more, ws_group = setup.default_rows(_ticked(data), "/u/code/here")
    assert [(r["kind"], r["path"]) for r in rows] == [
        ("folder", "/u/code/a"), ("folder", "/u/code/b")]
    # Welcome leaves out: the minor folder and the three groups.
    assert more == 4
    assert ws_group is None


def test_a_group_whose_folder_is_the_agents_folder_comes_in_with_it():
    data = {"candidates": [], "groups": [_group("grp_9", "/u/code/here")]}
    rows, more, ws_group = setup.default_rows(_ticked(data), "/u/code/here")
    assert rows == [] and more == 0
    assert ws_group["group_id"] == "grp_9"


def test_numbers_are_stable_and_new_rows_are_appended():
    first = [{"kind": "folder", "path": p, "name": p, "group_id": None} for p in ("/a", "/b", "/c")]
    listed, stored = setup.number_rows([], first)
    assert [(r["n"], r["path"]) for r in listed] == [(1, "/a"), (2, "/b"), (3, "/c")]
    # The scan ranked differently and found /d; /b is gone (imported since).
    again = [{"kind": "folder", "path": p, "name": p, "group_id": None} for p in ("/d", "/c", "/a")]
    listed2, stored2 = setup.number_rows(stored, again)
    assert [(r["n"], r["path"]) for r in listed2] == [(1, "/a"), (3, "/c"), (4, "/d")]
    # 2 stays /b's number: never reused for another folder.
    assert {r["n"]: r["path"] for r in stored2}[2] == "/b"


def test_the_numbered_list_is_kept_in_the_data_dir(tmp_path):
    rows = [{"kind": "folder", "path": "/a", "name": "a", "group_id": None, "n": 1}]
    setup.save_offer(str(tmp_path), "/w", rows, rows)
    offer = setup.load_offer(str(tmp_path))
    assert offer["workspace"] == "/w" and offer["rows"] == rows and offer["listed"] == [1]
    (tmp_path / setup.OFFER_FILE).write_text("{not json")
    assert setup.load_offer(str(tmp_path)) is None
    assert setup.load_offer(None) is None


@pytest.mark.parametrize("text,expected", [
    ("all", ("all", [])), (None, ("all", [])), (" ALL ", ("all", [])), ("none", ("none", [])),
    ("except:2,5", ("except", [2, 5])), ("except 5 2", ("except", [2, 5])),
    ("only: 1, 3", ("only", [1, 3])), ("only=3", ("only", [3])),
])
def test_choices(text, expected):
    assert setup.parse_choice(text) == expected


@pytest.mark.parametrize("text", ["some", "except", "only:", "all:2", "only:a,b", "except:-1"])
def test_bad_choices(text):
    with pytest.raises(ValueError):
        setup.parse_choice(text)


def test_choose_reports_numbers_that_name_nothing():
    rows = [{"n": n, "path": f"/{n}"} for n in (1, 2, 4)]
    assert setup.choose(rows, "except", [2, 3]) == ([rows[0], rows[2]], [3])
    assert setup.choose(rows, "only", [4, 9]) == ([rows[2]], [9])
    assert setup.choose(rows, "none", []) == ([], [])
    assert setup.choose(rows, "all", []) == (rows, [])


def test_follow_up_lines_for_each_shell():
    assert setup.follow_up("sh", None, "all") == \
        "curl -fsSL https://orbital.top/install.sh | sh -s -- --import all"
    assert setup.follow_up("sh", None, "except:2,5", "codex") == \
        "curl -fsSL https://orbital.top/install.sh | sh -s -- --import except:2,5 --agent codex"
    assert setup.follow_up("powershell", None, "only:1") == \
        "$env:ORBITAL_IMPORT='only:1'; irm https://orbital.top/install.ps1 | iex"
    assert setup.follow_up("powershell", None, "all", "claude-code") == \
        "$env:ORBITAL_IMPORT='all'; $env:ORBITAL_AGENT='claude-code'; irm https://orbital.top/install.ps1 | iex"
    # A test copy of the script prints its own address; nothing that could
    # break out of the line is taken.
    assert "http://127.0.0.1:9/install.sh" in setup.follow_up("sh", "http://127.0.0.1:9/install.sh", "all")
    assert "orbital.top" in setup.follow_up("sh", "https://x.example/a.sh; rm -rf ~", "all")


def _entry(slug, name, *, installed=True, ready=True, creds=True, login=True):
    return {"slug": slug, "name": name, "installed": installed, "ready": ready,
            "credentials_configured": creds, "supports_login": login, "auth_expired": False}


def test_agent_states_follow_the_welcome_band():
    assert setup.agent_state(_entry("a", "A")) == "ready"
    assert setup.agent_state(_entry("a", "A", ready=False, creds=False)) == "out"
    assert setup.agent_state(_entry("a", "A", ready=False, creds=False, login=False)) == "key"
    signed_out = {**_entry("a", "A", ready=False, creds=False, login=False),
                  "not_ready": {"reason": "signed_out", "detail": None}}
    assert setup.agent_state(signed_out) == "out"
    assert setup.agent_state(_entry("a", "A", ready=False)) == "off"
    assert setup.agent_state(_entry("a", "A", installed=False)) is None


_AGENTS = [_entry("claude-code", "Claude Code"), _entry("codex", "Codex"),
           _entry("cursor", "Cursor", ready=False, creds=False),
           _entry("gemini-cli", "Gemini CLI", installed=False)]


def test_the_report_is_plain_and_asks_once():
    rows = [{"n": 1, "kind": "folder", "path": "/h/code/api", "name": "api"},
            {"n": 2, "kind": "folder", "path": "/h/notes", "name": "notes"}]
    text = setup.report_text(agents=_AGENTS, workspace="/h/code/site", rows=rows, more=3,
                             still_scanning=False, shell="sh", url=None, home="/h")
    assert "Ready: Claude Code (claude-code), Codex (codex)" in text
    assert "Signed out: Cursor (cursor)" in text
    assert "Gemini" not in text  # not installed: not reported
    assert "Always brought in: site (~/code/site)" in _slashes(text)
    assert "  1. api (~/code/api)" in _slashes(text) and "  2. notes (~/notes)" in _slashes(text)
    assert "3 more" in text and "Import projects..." in text
    assert "bring all 3 projects into Orbital" in text
    assert "--import all" in text and "--import except:1,2" in text and "--import only:1,2" in text
    assert "--agent <your name>" in text
    assert "Do not run any of these before the user answers" in text
    for word in ("handoff", "daemon", "route", "endpoint", "API"):
        assert word not in text


def test_nothing_found_asks_nothing():
    text = setup.report_text(agents=_AGENTS, workspace="/h/site", rows=[], more=0,
                             still_scanning=False, shell="powershell", url=None, home="/h")
    assert "There is nothing to ask" in text
    assert "$env:ORBITAL_IMPORT='all'; irm https://orbital.top/install.ps1 | iex" in text
    assert "$env:ORBITAL_AGENT='<your name>';" in text


def test_no_agent_found_is_said_plainly():
    text = setup.report_text(agents=[], workspace="/h/site", rows=[], more=0,
                             still_scanning=True, shell="sh", url=None, home="/h")
    assert "none of the agents Orbital works with were found" in text
    assert "--agent" not in text
    assert "still looking" in text


# ---------------------------------------------------------------------------
# The routes
# ---------------------------------------------------------------------------


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(h))
    monkeypatch.delenv("ORBITAL_CODEX_HOME", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("AGENT_OS_API_KEY", raising=False)
    return h


class _Found:
    """Stands in for ``importable_projects`` (the Welcome list's data)."""

    def __init__(self):
        self.candidates: list[dict] = []
        self.groups: list[dict] = []
        self.status = "ready"
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        from agent_os.onboarding.import_scanner import path_key
        from agent_os.api.routes import onboarding as routes
        taken = {path_key(w) for w in routes._existing_workspaces()}
        return _ticked({"status": self.status,
                        "candidates": [{**c, "already_imported": path_key(c["path"]) in taken}
                                       for c in self.candidates],
                        "groups": [dict(g) for g in self.groups]})


def _client(tmp_path, monkeypatch, *, keyed=False, statuses=None, real_scan=False):
    from agent_os.api.routes import onboarding as routes
    from agent_os.api.routes import settings as settings_routes
    from agent_os.daemon_v2.settings_store import SettingsStore
    from agent_os.onboarding.history import HistoryScanner
    from agent_os.onboarding.history_paths import HistoryEnv
    from agent_os.onboarding.sources import claude_code

    store = None if keyed else SettingsStore(str(tmp_path / "settings-data"))
    tc, deps = build_client(tmp_path, keyed=keyed, statuses=statuses, settings_store=store)
    h = os.environ["HOME"]
    scanner = HistoryScanner(str(tmp_path / "orbital-data"), home=h,
                             sources=[claude_code.SOURCE], env=HistoryEnv.for_home(h))
    routes.configure(project_store=deps["project_store"], data_dir=str(tmp_path / "orbital-data"),
                     scanner=scanner)
    monkeypatch.setattr(settings_routes, "_setup_engine", deps["setup_engine"])
    found = None
    if not real_scan:
        found = _Found()
        monkeypatch.setattr(routes, "importable_projects", found)
    monkeypatch.setattr(routes, "_AGENT_SETUP_POLL_S", 0.01)
    tc.app.include_router(routes.router)
    shown: list[str] = []
    open_project.register_window(shown.append)
    deps.update(found=found, shown=shown, data_dir=tmp_path / "orbital-data")
    return tc, deps


@pytest.fixture(autouse=True)
def _teardown():
    yield
    from agent_os.api.routes import onboarding as routes
    routes.configure()
    open_project.clear_window()


def _folder(home: Path, name: str) -> Path:
    ws = home / "code" / name
    ws.mkdir(parents=True)
    (ws / "README.md").write_text("# x\n")
    return ws


def _wizard_pending(store) -> bool:
    """The SPA's first-run gate (web/src/utils/firstRun.ts needsSetupWizard)."""
    masked = store.get_masked()
    return not masked["llm"]["api_key_set"] and masked["setup"]["api_key_skipped"] is not True


def _report(tc, ws, **extra):
    return tc.post("/api/v2/onboarding/agent-setup", json={"workspace": str(ws), **extra})


def _answer(tc, choice="all", **extra):
    return tc.post("/api/v2/onboarding/agent-setup/import", json={"choice": choice, **extra})


@pytest.fixture
def fresh(tmp_path, home, monkeypatch):
    """A fresh install (no key, Welcome not done) whose scan found four
    projects in the agents' own lists, a folder known from a conversation or
    two, and a group of scattered conversations."""
    tc, deps = _client(tmp_path, monkeypatch)
    ws = _folder(home, "site")
    others = [_folder(home, n) for n in ("api", "notes", "tiny")]
    decks = _folder(home, "decks")
    deps["found"].candidates = [_cand(str(p)) for p in (ws, *others[:2], decks)] + [
        _cand(str(others[2]), minor=True)]
    deps["found"].groups = [_group("grp_scraps", str(_folder(home, "scraps")))]
    deps.update(ws=ws, others=others, decks=decks)
    return tc, deps


def _listing(folder_names):
    return sorted(os.listdir(folder_names))


def test_the_report_lists_and_numbers_without_changing_anything(fresh, home):
    tc, deps = fresh
    r = _report(tc, deps["ws"])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["state"] == "ask" and body["projects"] == 4 and body["more"] == 2
    text = body["text"]
    assert "Always brought in: site (~/code/site)" in _slashes(text)
    assert "  1. api (~/code/api)" in _slashes(text)
    assert "  2. notes (~/code/notes)" in _slashes(text)
    assert "  3. decks (~/code/decks)" in _slashes(text)
    assert "tiny" not in text and "scraps" not in text
    assert "Ready: claude-code (claude-code), codex (codex)" in text
    assert body["agents_ready"] == ["claude-code", "codex"]
    # A report changes nothing: no project, Welcome still pending, no window.
    assert [p for p in deps["project_store"].list_projects() if not p.get("is_scratch")] == []
    assert _wizard_pending(deps["settings_store"])
    assert deps["shown"] == []
    for p in (deps["ws"], *deps["others"]):
        assert _listing(p) == ["README.md"]


def test_the_numbers_the_user_saw_survive_a_rescan(fresh, home):
    tc, deps = fresh
    _report(tc, deps["ws"])
    late = _folder(home, "late")
    # The scan found another folder and ranks it first.
    deps["found"].candidates.insert(0, _cand(str(late)))
    text = _report(tc, deps["ws"]).json()["text"]
    assert "  1. api" in text and "  2. notes" in text and "  3. decks" in text
    assert "  4. late" in text
    # "except 1" still means api.
    r = _answer(tc, "except:1")
    created = {Path(c["workspace"]).name for c in r.json()["created"]}
    assert created == {"site", "notes", "decks", "late"}


def test_all_brings_in_the_list_and_the_folder_past_welcome(fresh, home):
    tc, deps = fresh
    _report(tc, deps["ws"])
    r = _answer(tc, "all", agent="codex")
    assert r.status_code == 200, r.text
    body = r.json()
    names = sorted(Path(c["workspace"]).name for c in body["created"])
    assert names == ["api", "decks", "notes", "site"]
    store = deps["project_store"]
    site = next(p for p in store.list_projects() if p.get("workspace") == str(deps["ws"]))
    # Welcome's own import: imported, deferred, nothing written into folders.
    assert site["imported"] is True and site["deferred_seed"] is True
    for p in (deps["ws"], *deps["others"]):
        assert _listing(p) == ["README.md"]
    # Past Welcome exactly as Start with no key leaves it.
    assert not _wizard_pending(deps["settings_store"])
    # The agent that ran the command answers there.
    assert site["default_pinned_target"] == "codex"
    assert deps["agent_manager"].effective_pinned_target(site["project_id"]) == "codex"
    assert body["agent"] == "codex" and body["answering"] == "codex"
    # The window comes forward on the agent's folder.
    assert deps["shown"] == [site["project_id"]]
    assert "Brought 4 projects into Orbital." in body["text"]
    assert "Orbital is open on site (~/code/site). codex answers there." in _slashes(body["text"])


def test_all_leaves_out_conversation_folders_but_always_brings_the_agents_folder(fresh, home):
    """``--import all`` is what Welcome pre-ticks, so a folder known only from
    conversations is counted, not listed, and not brought in; the agent's own
    folder comes in either way."""
    tc, deps = fresh
    for c in deps["found"].candidates:
        if c["path"] in (str(deps["ws"]), str(deps["others"][1])):  # site, notes
            c.update(native=False, native_in=[])
    body = _report(tc, deps["ws"]).json()
    text = body["text"]
    assert "  1. api (~/code/api)" in _slashes(text)
    assert "  2. decks (~/code/decks)" in _slashes(text)
    assert "notes" not in text
    # notes, tiny and the group are counted, never listed.
    assert body["more"] == 3 and "known only from past conversations" in text
    body = _answer(tc, "all").json()
    assert sorted(Path(c["workspace"]).name for c in body["created"]) == ["api", "decks", "site"]


@pytest.mark.parametrize("choice,expected", [
    ("except:2", ["api", "decks", "site"]),
    ("only:3", ["decks", "site"]),
    ("none", ["site"]),
])
def test_except_only_and_none(fresh, home, choice, expected):
    tc, deps = fresh
    _report(tc, deps["ws"])
    body = _answer(tc, choice).json()
    assert sorted(Path(c["workspace"]).name for c in body["created"]) == expected


def test_a_number_that_names_nothing_is_said_and_skipped(fresh, home):
    tc, deps = fresh
    _report(tc, deps["ws"])
    body = _answer(tc, "only:2,9").json()
    assert sorted(Path(c["workspace"]).name for c in body["created"]) == ["notes", "site"]
    assert "There is no project 9 on the list" in body["text"]


@pytest.mark.parametrize("agent", ["cursor", "nope", "<your name>", ""])
def test_an_agent_that_is_not_ready_is_ignored(tmp_path, home, monkeypatch, agent):
    statuses = default_statuses() + [agent_status("cursor", creds=False)]
    tc, deps = _client(tmp_path, monkeypatch, statuses=statuses)
    ws = _folder(home, "site")
    _report(tc, ws)
    body = _answer(tc, "all", agent=agent).json()
    pid = body["project_id"]
    assert deps["project_store"].get_project(pid).get("default_pinned_target") in (None, "")
    # Keyless: Orbital's existing default, the first ready worker.
    assert body["answering"] == "claude-code"
    if agent:
        assert f"--agent {agent} was not used: it is not a ready agent" in body["text"]


def test_a_late_answer_after_the_user_used_welcome_duplicates_nothing(fresh, home):
    tc, deps = fresh
    _report(tc, deps["ws"])
    # The user opened the window and pressed Start on Welcome themselves.
    r = tc.post("/api/v2/onboarding/import", json={"folders": [str(deps["others"][0])]})
    assert r.status_code == 200
    deps["settings_store"].mutate(lambda s: setattr(s, "setup_api_key_skipped", True))
    body = _answer(tc, "all", agent="codex").json()
    names = sorted(Path(c["workspace"]).name for c in body["created"])
    assert names == ["decks", "notes", "site"]
    workspaces = [p["workspace"] for p in deps["project_store"].list_projects() if p.get("workspace")]
    assert len(workspaces) == len(set(workspaces))
    assert "(1 was already there)" in body["text"]


def test_an_existing_projects_agent_is_never_changed(fresh, home):
    tc, deps = fresh
    tc.post("/api/v2/onboarding/import", json={"folders": [str(deps["ws"])]})
    site = next(p for p in deps["project_store"].list_projects() if p.get("workspace") == str(deps["ws"]))
    deps["agent_manager"].set_default_pinned_target(site["project_id"], "claude-code")
    _report(tc, deps["ws"])
    body = _answer(tc, "none", agent="codex").json()
    assert deps["project_store"].get_project(site["project_id"])["default_pinned_target"] == "claude-code"
    assert body["project_id"] == site["project_id"] and body["answering"] == "claude-code"
    assert "--agent codex was not used: this folder was already a project" in body["text"]


def test_an_answer_without_a_report_uses_the_default_list(fresh, home):
    tc, deps = fresh
    body = _answer(tc, "all", workspace=str(deps["ws"])).json()
    assert sorted(Path(c["workspace"]).name for c in body["created"]) == ["api", "decks", "notes", "site"]


def test_a_bad_answer_is_refused_and_changes_nothing(fresh, home):
    tc, deps = fresh
    _report(tc, deps["ws"])
    r = _answer(tc, "some of them")
    assert r.status_code == 400
    assert [p for p in deps["project_store"].list_projects() if not p.get("is_scratch")] == []
    assert _wizard_pending(deps["settings_store"])


@pytest.mark.parametrize("which", ["home", "root", "missing", "relative"])
def test_refused_folders_change_nothing(fresh, home, which):
    tc, deps = fresh
    path = {"home": str(home), "root": os.path.abspath(os.sep),
            "missing": str(home / "gone"), "relative": "."}[which]
    assert _report(tc, path).status_code == 400
    assert _answer(tc, "all", workspace=path).status_code == 400
    assert [p for p in deps["project_store"].list_projects() if not p.get("is_scratch")] == []
    assert _wizard_pending(deps["settings_store"])


def test_the_scan_is_waited_for_then_reported_as_it_is(fresh, home):
    tc, deps = fresh
    deps["found"].status = "scanning"
    r = _report(tc, deps["ws"], wait=0.05, final=False)
    assert r.json()["state"] == "scanning" and "still looking" in r.json()["text"]
    r = _report(tc, deps["ws"], wait=0.05, final=True)
    assert r.json()["state"] == "ask"
    assert "Orbital was still looking when this was printed" in r.json()["text"]


def test_nothing_found_still_finishes_on_the_folder(tmp_path, home, monkeypatch):
    tc, deps = _client(tmp_path, monkeypatch)
    ws = _folder(home, "site")
    body = _report(tc, ws, shell="powershell").json()
    assert body["state"] == "nothing_to_ask"
    assert "$env:ORBITAL_IMPORT='all'; irm https://orbital.top/install.ps1 | iex" in body["text"]
    body = _answer(tc, "all").json()
    assert [Path(c["workspace"]).name for c in body["created"]] == ["site"]


def test_no_agent_ready_and_no_key_still_finishes(tmp_path, home, monkeypatch):
    statuses = [agent_status("built-in"), agent_status("claude-code", creds=False)]
    tc, deps = _client(tmp_path, monkeypatch, statuses=statuses)
    ws = _folder(home, "site")
    text = _report(tc, ws).json()["text"]
    # Signed out (or, without its manifest here, "needs a key"): never ready.
    assert "claude-code (claude-code)" in text and "Ready:" not in text
    assert "--agent" not in text
    body = _answer(tc, "all", agent="claude-code").json()
    assert body["answering"] is None
    assert "add an API key or sign in an agent" in body["text"]
    assert not _wizard_pending(deps["settings_store"])
    assert deps["shown"] == [body["project_id"]]


def test_already_set_up_opens_the_folder_at_once(tmp_path, home, monkeypatch):
    tc, deps = _client(tmp_path, monkeypatch, keyed=True)
    ws = _folder(home, "site")
    before = deps["settings_store"].get()
    body = _report(tc, ws).json()
    assert body["state"] == "opened" and body["created"] is True
    assert _slashes(body["text"]) == ("Orbital is already set up. It added site (~/code/site) "
                            "as a project and opened it.")
    assert deps["shown"] == [body["project_id"]]
    assert sorted(os.listdir(ws)) == ["README.md"]
    assert deps["settings_store"].get() is before or deps["settings_store"].get() == before
    # Again: the same project, not a second one.
    again = _report(tc, ws).json()
    assert again["project_id"] == body["project_id"] and again["created"] is False
    assert "already one of its projects" in again["text"]
    assert len([p for p in deps["project_store"].list_projects() if not p.get("is_scratch")]) == 1


def test_a_project_named_in_codex_keeps_its_name(tmp_path, home, monkeypatch):
    """Both ways the command creates projects: from its list, and the folder
    it opens at once when Orbital is already set up."""
    site, api = _folder(home, "site"), _folder(home, "api")
    codex = home / ".codex"
    codex.mkdir()
    (codex / ".codex-global-state.json").write_text(json.dumps({
        "local-projects": {"1": {"name": "我的网站", "rootPaths": [str(site)]},
                           "2": {"name": "The API", "rootPaths": [str(api)]}},
        "project-order": ["1", "2"]}), encoding="utf-8")
    monkeypatch.setenv("ORBITAL_CODEX_HOME", str(codex))
    tc, deps = _client(tmp_path, monkeypatch, real_scan=True)
    body = _report(tc, site, wait=20).json()
    assert "  1. The API (~/code/api)" in _slashes(body["text"])
    body = _answer(tc, "all").json()
    assert sorted(c["name"] for c in body["created"]) == ["The API", "我的网站"]
    late = _folder(home, "late")
    (codex / ".codex-global-state.json").write_text(json.dumps({
        "local-projects": {"3": {"name": "Late one", "rootPaths": [str(late)]}}}), encoding="utf-8")
    body = _report(tc, late).json()  # already past Welcome
    assert body["state"] == "opened"
    assert deps["project_store"].get_project(body["project_id"])["name"] == "Late one"


def test_a_user_who_skipped_the_key_on_welcome_counts_as_set_up(tmp_path, home, monkeypatch):
    tc, deps = _client(tmp_path, monkeypatch)
    deps["settings_store"].mutate(lambda s: setattr(s, "setup_api_key_skipped", True))
    assert _report(tc, _folder(home, "site")).json()["state"] == "opened"


def _transcript(path, sid, cwd, first, ts="2026-11-20T10:00:00Z"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = [{"type": "user", "sessionId": sid, "cwd": cwd, "timestamp": ts, "entrypoint": "cli",
             "message": {"role": "user", "content": first}},
            {"type": "assistant", "sessionId": sid, "cwd": cwd, "timestamp": ts,
             "message": {"model": "m", "content": [{"type": "text", "text": "done"}]}}]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))


def test_end_to_end_over_the_real_scan(tmp_path, home, monkeypatch):
    """The real scan, as Welcome reads it: no agent project list here, so the
    three most recently active conversation folders are the default."""
    from agent_os.onboarding.history import clear_git_cache

    ws = _folder(home, "site")
    api = _folder(home, "api")
    subprocess.run(["git", "init", "-q", str(api)], check=True)
    clear_git_cache()
    projects = home / ".claude" / "projects"
    for i in range(3):
        _transcript(projects / "site" / f"s{i}.jsonl", f"s{i}", str(ws), f"fix the header {i}")
        _transcript(projects / "api" / f"a{i}.jsonl", f"a{i}", str(api), f"add the route {i}")
    tc, deps = _client(tmp_path, monkeypatch, real_scan=True)
    body = _report(tc, ws, wait=20).json()
    assert body["state"] == "ask", body
    assert "  1. api (~/code/api)" in _slashes(body["text"])
    assert "site" not in body["text"].split("Always brought in:")[1].split("\n", 1)[1]
    body = _answer(tc, "all", agent="claude-code").json()
    assert sorted(Path(c["workspace"]).name for c in body["created"]) == ["api", "site"]
    assert body["answering"] == "claude-code"
    assert sorted(os.listdir(ws)) == ["README.md"]


# ---------------------------------------------------------------------------
# The desktop side
# ---------------------------------------------------------------------------


def _write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    return path


def test_hold_path_is_beside_the_daemon_pid_file(home):
    from agent_os.utils import pid_file
    assert open_project.hold_path().parent == Path(str(home)) / "orbital"
    assert pid_file._DEFAULT_PID_PATH.parent.name == "orbital"


def test_a_fresh_hold_is_taken_once(tmp_path):
    p = _write(tmp_path / "agent-setup.json", {"version": 1, "created": time.time()})
    assert open_project.take_hold(p) is True
    assert not p.exists()
    assert open_project.take_hold(p) is False


def test_a_windows_written_hold_with_bom_is_taken(tmp_path):
    raw = b"\xef\xbb\xbf" + json.dumps({"version": 1, "created": int(time.time())}).encode()
    assert open_project.take_hold(_write(tmp_path / "h.json", raw)) is True


@pytest.mark.parametrize("content", [
    b"not json", {"version": 2, "created": 0}, {"version": 1}, {"version": 1, "created": True},
    {"version": 1, "created": 1.0}, {"version": 1, "created": "now"}, [],
])
def test_a_bad_or_stale_hold_is_ignored_and_deleted(tmp_path, content):
    p = _write(tmp_path / "h.json", content)
    assert open_project.take_hold(p) is False
    assert not p.exists()


def test_a_hold_from_the_future_is_ignored(tmp_path):
    p = _write(tmp_path / "h.json", {"version": 1, "created": time.time() + 3600})
    assert open_project.take_hold(p) is False


@pytest.mark.parametrize("base,expected", [
    ("http://127.0.0.1:8000", "http://127.0.0.1:8000/?project=p1"),
    ("http://127.0.0.1:8000/?chrome=mac-inline", "http://127.0.0.1:8000/?chrome=mac-inline&project=p1"),
])
def test_launch_url_carries_the_project(base, expected):
    assert open_project.launch_url(base, "p1") == expected
    assert open_project.launch_url(base, None) == base


def test_window_script_dispatches_the_event_with_an_escaped_id():
    js = open_project.open_project_js('a"b')
    assert "orbital:open-project" in js and '"a\\"b"' in js


class _Win:
    """A pywebview window that records calls and fires ``loaded``."""

    def __init__(self, reveal_ref):
        self.calls: list[tuple] = []
        self.reveal_ref = reveal_ref

    def load_url(self, url):
        self.calls.append(("load", url))
        threading.Timer(0.02, lambda: self.reveal_ref[0].on_loaded()).start()

    def show(self):
        self.calls.append(("show",))

    def evaluate_js(self, js):
        self.calls.append(("js", js))


def _reveal(hidden: bool):
    state = {"hidden": hidden}
    ref: list = []
    win = _Win(ref)
    activated = []
    rv = open_project.Reveal(win, "http://127.0.0.1:1/?chrome=mac-inline",
                             is_hidden=lambda: state["hidden"],
                             mark_shown=lambda: state.__setitem__("hidden", False),
                             activate=lambda: activated.append(1),
                             first_load_s=2, reload_s=2)
    ref.append(rv)
    return rv, win, state, activated


def test_a_held_window_is_reloaded_on_the_project_before_it_shows():
    rv, win, state, activated = _reveal(hidden=True)
    rv.on_loaded()  # the held Welcome page loaded
    rv("p1")
    assert win.calls[0] == ("load", "http://127.0.0.1:1/?chrome=mac-inline&project=p1")
    assert win.calls[-1] == ("show",)
    assert state["hidden"] is False and activated == [1]


def test_a_shown_window_switches_in_place():
    rv, win, state, activated = _reveal(hidden=False)
    rv.on_loaded()
    rv("p1")
    assert [c[0] for c in win.calls] == ["js", "show"]
    assert "p1" in win.calls[0][1]


def test_a_show_before_the_first_page_waits_for_it():
    rv, win, state, _ = _reveal(hidden=True)
    threading.Timer(0.1, rv.on_loaded).start()
    t0 = time.monotonic()
    rv("p1")
    assert time.monotonic() - t0 >= 0.09
    assert win.calls[-1] == ("show",)


def test_a_show_before_the_window_exists_is_kept_for_it():
    open_project.clear_window()
    assert open_project.show_project("p9") is False
    got = threading.Event()
    seen = []
    open_project.register_window(lambda pid: (seen.append(pid), got.set()))
    assert got.wait(2) and seen == ["p9"]


def test_a_failing_window_never_fails_the_caller():
    def boom(_pid):
        raise RuntimeError("no window")
    open_project.register_window(boom)
    assert open_project.show_project("p1") is False


def test_both_bundles_ship_the_marker():
    root = Path(__file__).resolve().parents[2]
    assert (root / "agent_os" / "desktop" / open_project.MARKER_NAME).is_file()
    for spec in ("agentos-macos.spec", "agentos.spec"):
        text = (root / "agent_os" / "desktop" / spec).read_text(encoding="utf-8")
        assert f"'{open_project.MARKER_NAME}'), 'agent_os/desktop')" in text


def test_desktop_main_holds_the_window_only_on_a_fresh_hold(home, monkeypatch):
    from agent_os.desktop import main as desktop_main
    assert desktop_main._take_agent_hold() is False
    _write(open_project.hold_path(), {"version": 1, "created": time.time()})
    assert desktop_main._take_agent_hold() is True
    assert not open_project.hold_path().exists()
    monkeypatch.setattr(open_project, "take_hold", lambda: 1 / 0)
    assert desktop_main._take_agent_hold() is False


def test_desktop_main_creates_a_held_window_hidden_and_does_not_activate():
    import inspect

    from agent_os.desktop import main as desktop_main
    src = inspect.getsource(desktop_main.open_window)
    assert "hidden=held" in src
    assert "func=None if held else _activate_macos" in src
    assert "open_project.register_window(reveal)" in src
    assert "open_window(port, held=_take_agent_hold())" in inspect.getsource(desktop_main.main)
