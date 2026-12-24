# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Which rows the import list ticks, and under which agent it shows them.

1216 ticked what was worked on in the last 30 days: folders rebuilt from
conversations. 2026-12-23 replaced that rule: the projects the user already
made in an agent that keeps a project list (Codex, Claude Cowork) are ticked,
folders known only from conversations are not, and only when no agent list
exists at all are the three most recently active folders ticked, so Start is
never empty for a Claude Code only user.

The rule lives on the daemon (``import_scanner.apply_default_ticks``: a
``group`` and a ``preticked`` on every row of the importable-projects
payload), so the Welcome page, the in-app Import dialog and the install
command's ``--import all`` all follow it.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi import FastAPI

from agent_os.onboarding import agent_setup as setup
from agent_os.onboarding.import_scanner import ImportCandidate, apply_default_ticks

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


def _ago(days):
    return None if days is None else (NOW - timedelta(days=days)).isoformat()


def _native(path, *agents, days=1.0, imported=False, by=None):
    agents = list(agents or ("codex",))
    by = by or {}
    return {"path": path, "name": "My " + path.rsplit("/", 1)[-1], "minor": False,
            "already_imported": imported, "source": agents[0], "native": True, "native_in": agents,
            "session_count": sum(by.values()), "by_agent": by, "last_activity": _ago(days)}


def _conv(path, *, days=1.0, imported=False, by=None, source=None):
    by = {"claude-code": 5} if by is None else by
    return {"path": path, "name": path.rsplit("/", 1)[-1], "minor": sum(by.values()) < 3,
            "already_imported": imported, "source": source or max(by, key=by.get), "native": False,
            "native_in": [], "session_count": sum(by.values()), "by_agent": by,
            "last_activity": _ago(days)}


def _vault(path):
    return _conv(path, by={}, source="obsidian")


def _group(gid, folder, *, days=1.0):
    return {"id": gid, "suggested_folder": folder, "session_count": 3, "by_agent": {"codex": 3},
            "reasons": [], "members": [], "last_activity": _ago(days)}


def _ticked(rows):
    return [r.get("path") or r.get("id") for r in rows if r["preticked"]]


def _groups(rows):
    return {r["path"]: r["group"] for r in rows}


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


def test_the_agents_own_projects_are_ticked_and_conversation_folders_are_not():
    rows = [_native("/u/a", days=400), _native("/u/b", days=None), _native("/u/c", "claude-cowork"),
            _conv("/u/today", days=0.1), _conv("/u/old", days=400)]
    apply_default_ticks(rows, [])
    # Age says nothing about a project the user made.
    assert _ticked(rows) == ["/u/a", "/u/b", "/u/c"]
    assert _groups(rows) == {"/u/a": "codex", "/u/b": "codex", "/u/c": "claude-cowork",
                             "/u/today": "claude-code", "/u/old": "claude-code"}
    assert all(isinstance(r["preticked"], bool) for r in rows)


def test_one_or_two_conversations_and_folders_codex_does_not_list_go_to_other():
    rows = [_native("/u/a"),
            _conv("/u/tiny", by={"claude-code": 2}),
            _conv("/u/three", by={"claude-code": 3}),
            _conv("/u/codex-only", by={"codex": 40}),
            # Codex has said which folders are its projects: this one is
            # listed under the agent that keeps no list.
            _conv("/u/both", by={"codex": 40, "claude-code": 1, "pi": 2})]
    apply_default_ticks(rows, [])
    assert _groups(rows) == {"/u/a": "codex", "/u/tiny": "other", "/u/three": "claude-code",
                             "/u/codex-only": "other", "/u/both": "pi"}
    assert _ticked(rows) == ["/u/a"]


def test_without_a_codex_list_codex_folders_are_listed_under_codex():
    rows = [_native("/u/a", "claude-cowork"), _conv("/u/c", by={"codex": 9, "claude-code": 1})]
    apply_default_ticks(rows, [])
    assert _groups(rows)["/u/c"] == "codex"


def test_a_folder_native_in_two_agents_closes_both_lists():
    rows = [_native("/u/a", "codex", "claude-cowork"), _conv("/u/c", by={"codex": 9})]
    apply_default_ticks(rows, [])
    assert _groups(rows) == {"/u/a": "codex", "/u/c": "other"}


def test_vaults_and_groups_are_never_ticked():
    for native in ([_native("/u/a")], []):
        rows, groups = [*native, _vault("/u/vault")], [_group("g", "/u/decks")]
        apply_default_ticks(rows, groups)
        assert "/u/vault" not in _ticked(rows) and _groups(rows)["/u/vault"] == "other"
        assert _ticked(groups) == []


def test_no_agent_list_ticks_the_three_most_recent_folders_in_the_open():
    rows = [_conv("/u/a", days=40), _conv("/u/b", days=200), _conv("/u/tiny", days=1, by={"codex": 1}),
            _conv("/u/d", days=None), _conv("/u/e", days=60),
            # Newer than all of them, but already a project, or a vault.
            _conv("/u/in", days=0, imported=True), _vault("/u/vault")]
    apply_default_ticks(rows, [])
    assert sorted(_ticked(rows)) == ["/u/a", "/u/e", "/u/tiny"]
    # A ticked folder is never in "other folders", however small.
    assert all(r["group"] != "other" for r in rows if r["preticked"])
    assert _groups(rows)["/u/tiny"] == "codex"


def test_fewer_than_three_folders_ticks_what_there_is():
    rows = [_conv("/u/a", days=None), _vault("/u/vault")]
    apply_default_ticks(rows, [])
    assert _ticked(rows) == ["/u/a"]
    apply_default_ticks([], [])


def test_an_already_imported_native_project_still_counts_as_a_list():
    """The three-folder rule is for a computer with no agent list at all."""
    rows = [_native("/u/a", imported=True), _conv("/u/b")]
    apply_default_ticks(rows, [])
    assert _ticked(rows) == []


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
    yield
    routes.configure()


async def test_the_importable_projects_payload_carries_the_default(_scratch_home, monkeypatch):
    from agent_os.api.routes import onboarding as routes

    fake = [
        ImportCandidate(source="codex", name="氛围桌面", path="/p/desk", native_in=["codex"]),
        ImportCandidate(source="claude-code", name="fresh", path="/p/fresh", session_count=4,
                        by_agent={"claude-code": 4}, last_activity=_ago(0)),
    ]
    monkeypatch.setattr(routes, "scan_importable_projects", lambda **_kw: fake)
    app = FastAPI()
    routes.configure(scanner=_StubScanner())
    app.include_router(routes.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        body = (await c.get("/api/v2/onboarding/importable-projects")).json()
    assert [(c["name"], c["group"], c["native"], c["preticked"]) for c in body["candidates"]] == [
        ("氛围桌面", "codex", True, True), ("fresh", "claude-code", False, False)]


# ---------------------------------------------------------------------------
# The install command's list is the same default
# ---------------------------------------------------------------------------


def test_the_install_list_numbers_only_what_welcome_ticks():
    data = {"candidates": [_native("/u/code/a"), _native("/u/code/here"), _conv("/u/code/b"),
                           _conv("/u/code/tiny", by={"codex": 1})],
            "groups": [_group("g_new", "/u/decks")]}
    apply_default_ticks(data["candidates"], data["groups"])
    rows, more, ws_group = setup.default_rows(data, "/u/code/here")
    assert [(r["kind"], r["path"], r["name"]) for r in rows] == [("folder", "/u/code/a", "My a")]
    assert more == 3  # counted, never listed
    assert ws_group is None


def test_the_install_list_follows_the_three_folder_rule_too():
    data = {"candidates": [_conv(f"/u/code/p{i}", days=40 + i) for i in range(5)], "groups": []}
    apply_default_ticks(data["candidates"], data["groups"])
    rows, more, _ = setup.default_rows(data, "/u/elsewhere")
    assert [r["path"] for r in rows] == ["/u/code/p0", "/u/code/p1", "/u/code/p2"]
    assert more == 2


def test_a_group_on_the_agents_folder_still_comes_in_with_it():
    data = {"candidates": [], "groups": [_group("g_here", "/u/code/here", days=200)]}
    apply_default_ticks(data["candidates"], data["groups"])
    rows, more, ws_group = setup.default_rows(data, "/u/code/here")
    assert rows == [] and more == 0
    assert ws_group["group_id"] == "g_here"
