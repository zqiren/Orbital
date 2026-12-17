# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1216: which projects the import list ticks by default.

Telemetry showed the list ticking nearly every folder in a user's history
(median 23) and most users pressing Start without touching it, while users who
do choose keep a median of 3. The default now looks like what choosers pick:
what was worked on in the last 30 days (``history.LEFT_OFF_WINDOW``). Older
folders stay on the list, unticked. When nothing is recent but real folders
exist, the three most recently active are ticked, so Start is never empty.

The rule lives on the daemon (``import_scanner.apply_default_ticks``, a
``preticked`` field on every row of the importable-projects payload) so the
Welcome page, the in-app Import dialog and the install command's
``--import all`` all follow it.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi import FastAPI

from agent_os.onboarding import agent_setup as setup
from agent_os.onboarding.history import LEFT_OFF_WINDOW
from agent_os.onboarding.import_scanner import ImportCandidate, apply_default_ticks

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


def _ago(days: float) -> str:
    return (NOW - timedelta(days=days)).isoformat()


def _cand(path, *, days=1.0, minor=False, imported=False, source="claude-code"):
    return {"path": path, "name": path.rsplit("/", 1)[-1], "minor": minor,
            "already_imported": imported, "source": source, "session_count": 5,
            "last_activity": None if days is None else _ago(days)}


def _group(gid, folder, *, days=1.0):
    return {"id": gid, "suggested_folder": folder, "session_count": 3, "by_agent": {"codex": 3},
            "reasons": [], "members": [], "last_activity": None if days is None else _ago(days)}


def _ticked(rows):
    return [r.get("path") or r.get("id") for r in rows if r["preticked"]]


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


def test_the_window_is_the_left_off_window():
    # One number for "worked on lately"; the import list does not invent its own.
    assert LEFT_OFF_WINDOW == timedelta(days=30)


def test_only_folders_worked_on_in_the_last_30_days_are_ticked():
    cands = [_cand("/u/now", days=0.1), _cand("/u/week", days=7), _cand("/u/edge", days=29.9),
             _cand("/u/old", days=31), _cand("/u/ancient", days=400), _cand("/u/never", days=None)]
    apply_default_ticks(cands, [], now=NOW)
    assert _ticked(cands) == ["/u/now", "/u/week", "/u/edge"]
    # Every row carries the field, ticked or not.
    assert all(isinstance(c["preticked"], bool) for c in cands)


def test_a_recent_minor_or_already_imported_folder_is_not_ticked():
    cands = [_cand("/u/real", days=1), _cand("/u/tiny", days=1, minor=True),
             _cand("/u/in", days=1, imported=True)]
    apply_default_ticks(cands, [], now=NOW)
    assert _ticked(cands) == ["/u/real"]


def test_groups_follow_the_same_window():
    groups = [_group("g_new", "/u/decks", days=2), _group("g_old", "/u/slides", days=90),
              _group("g_none", "/u/x", days=None), _group("g_nofolder", None, days=2)]
    apply_default_ticks([_cand("/u/real", days=1)], groups, now=NOW)
    # A recent group with no folder is still ticked (it is sent once the user
    # picks a folder, exactly as before); an old or undated group is not.
    assert _ticked(groups) == ["g_new", "g_nofolder"]


def test_nothing_recent_ticks_the_three_most_recently_active_real_folders():
    cands = [_cand("/u/a", days=40), _cand("/u/b", days=200), _cand("/u/c", days=35),
             _cand("/u/d", days=None), _cand("/u/e", days=60),
             # Newer than all of them, but minor / already a project: never picked.
             _cand("/u/tiny", days=31, minor=True), _cand("/u/in", days=31, imported=True)]
    groups = [_group("g_old", "/u/decks", days=90)]
    apply_default_ticks(cands, groups, now=NOW)
    assert sorted(_ticked(cands)) == ["/u/a", "/u/c", "/u/e"]
    assert _ticked(groups) == []


def test_the_fallback_takes_what_there_is_when_fewer_than_three():
    cands = [_cand("/u/a", days=None), _cand("/u/tiny", days=90, minor=True)]
    apply_default_ticks(cands, [], now=NOW)
    assert _ticked(cands) == ["/u/a"]


def test_no_real_folders_means_nothing_ticked():
    cands = [_cand("/u/tiny", days=90, minor=True), _cand("/u/in", days=90, imported=True)]
    apply_default_ticks(cands, [], now=NOW)
    assert _ticked(cands) == []


def test_a_recent_group_with_a_folder_counts_as_something_to_start_with():
    cands = [_cand("/u/a", days=40), _cand("/u/b", days=50)]
    groups = [_group("g_new", "/u/decks", days=3)]
    apply_default_ticks(cands, groups, now=NOW)
    assert _ticked(cands) == [] and _ticked(groups) == ["g_new"]


def test_a_recent_group_without_a_folder_does_not_stop_the_fallback():
    # It would not be imported, so Start would bring nothing in.
    cands = [_cand("/u/a", days=40), _cand("/u/b", days=50)]
    groups = [_group("g_nofolder", None, days=3)]
    apply_default_ticks(cands, groups, now=NOW)
    assert sorted(_ticked(cands)) == ["/u/a", "/u/b"]


def test_now_defaults_to_the_clock():
    cands = [_cand("/u/a", days=None)]
    cands[0]["last_activity"] = datetime.now(timezone.utc).isoformat()
    old = _cand("/u/b", days=None)
    old["last_activity"] = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    apply_default_ticks([*cands, old], [])
    assert cands[0]["preticked"] is True and old["preticked"] is False


# ---------------------------------------------------------------------------
# The route carries it
# ---------------------------------------------------------------------------


class _StubScanner:
    def start(self):
        pass

    def refresh(self):
        return False

    def status(self):
        return {"status": "scanning", "sessions_total": 0, "by_agent": {}}

    def analysis(self):
        return None


@pytest.fixture
def _scratch_home(tmp_path, monkeypatch):
    from agent_os.api.routes import onboarding as routes
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(tmp_path / "home"))
    routes._reset_repo_walk()
    yield
    routes._reset_repo_walk()
    routes.configure()


async def test_the_importable_projects_payload_carries_the_default(_scratch_home, monkeypatch):
    from agent_os.api.routes import onboarding as routes

    now = datetime.now(timezone.utc)
    fake = [
        ImportCandidate(source="claude-code", name="fresh", path="/p/fresh", session_count=4,
                        last_activity=(now - timedelta(days=2)).isoformat()),
        ImportCandidate(source="claude-code", name="stale", path="/p/stale", session_count=9,
                        last_activity=(now - timedelta(days=120)).isoformat()),
        ImportCandidate(source="codex", name="undated", path="/p/undated", session_count=3),
    ]
    monkeypatch.setattr(routes, "scan_importable_projects", lambda **_kw: fake)
    app = FastAPI()
    routes.configure(scanner=_StubScanner())
    app.include_router(routes.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        body = (await c.get("/api/v2/onboarding/importable-projects")).json()
    assert {c["name"]: c["preticked"] for c in body["candidates"]} == {
        "fresh": True, "stale": False, "undated": False}


# ---------------------------------------------------------------------------
# The install command's list is the same default
# ---------------------------------------------------------------------------


def test_the_install_list_numbers_only_what_welcome_ticks():
    data = {"candidates": [_cand("/u/code/a", days=2), _cand("/u/code/here", days=300),
                           _cand("/u/code/old", days=45), _cand("/u/code/tiny", days=1, minor=True)],
            "groups": [_group("g_new", "/u/decks", days=4), _group("g_old", "/u/slides", days=80)]}
    apply_default_ticks(data["candidates"], data["groups"], now=NOW)
    rows, more, ws_group = setup.default_rows(data, "/u/code/here")
    assert [(r["kind"], r["path"]) for r in rows] == [("folder", "/u/code/a"), ("group", "/u/decks")]
    # Counted, never listed: the old folder, the minor folder, the old group.
    assert more == 3
    assert ws_group is None


def test_the_install_list_follows_the_fallback_too():
    data = {"candidates": [_cand(f"/u/code/p{i}", days=40 + i) for i in range(5)], "groups": []}
    apply_default_ticks(data["candidates"], data["groups"], now=NOW)
    rows, more, _ = setup.default_rows(data, "/u/elsewhere")
    assert [r["path"] for r in rows] == ["/u/code/p0", "/u/code/p1", "/u/code/p2"]
    assert more == 2


def test_an_old_group_on_the_agents_folder_still_comes_in_with_it():
    data = {"candidates": [], "groups": [_group("g_here", "/u/code/here", days=200)]}
    apply_default_ticks(data["candidates"], data["groups"], now=NOW)
    rows, more, ws_group = setup.default_rows(data, "/u/code/here")
    assert rows == [] and more == 0
    assert ws_group["group_id"] == "g_here"
