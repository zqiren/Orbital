# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 237: one click copies the user's Claude Code or Codex rules file into
their empty preferences.

``GET /settings`` names the files and never carries their text. ``PUT
/settings`` with ``copy_rules_from`` reads the file and writes the preferences
only while those are empty, checked under the settings lock.

Every home the code can look in is a temp folder, and ``homes`` refuses to go
on if one is not: no test here can reach the real rules or preferences.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api.routes import settings as settings_routes
from agent_os.daemon_v2.settings_store import SettingsStore, resolve_preferences_path
from agent_os.onboarding import history_paths

URL = "/api/v2/settings"
CLAUDE_RULES = "# Rules\n\nAnswer in this order:\n- 先说结论，再说理由。\n- Use metric units.\n"
CODEX_RULES = "Run the tests before you say it works.\n"


class _NoKeys:
    """A Keychain stand-in that holds nothing."""

    def get(self, _card_id):
        return None

    def source(self, _card_id):
        return "none"

    def get_legacy(self):
        return None

    def delete_legacy(self):
        return None


@pytest.fixture(autouse=True)
def homes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    claude, codex = home / ".claude", home / ".codex"
    claude.mkdir(parents=True)
    codex.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(home))
    monkeypatch.setenv("ORBITAL_CODEX_HOME", str(codex))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude))
    prefs = home / "orbital" / "user_preferences.md"
    assert history_paths.claude_dir() == str(claude)
    assert history_paths.codex_dir() == str(codex)
    assert resolve_preferences_path(None) == str(prefs)
    return SimpleNamespace(claude=claude / "CLAUDE.md", codex=codex / "AGENTS.md",
                           override=codex / "AGENTS.override.md", prefs=prefs)


@pytest.fixture
def rules(homes):
    """Both rules files, checked to be unchanged when the test ends."""
    homes.claude.write_bytes(CLAUDE_RULES.encode("utf-8"))
    homes.codex.write_bytes(CODEX_RULES.encode("utf-8"))
    before = homes.claude.read_bytes(), homes.codex.read_bytes()
    yield homes
    assert (homes.claude.read_bytes(), homes.codex.read_bytes()) == before


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    return folder


@pytest.fixture
def client(data_dir, monkeypatch):
    store = SettingsStore(str(data_dir), card_key_store=_NoKeys())
    monkeypatch.setattr(settings_routes, "_settings_store", store)
    app = FastAPI()
    app.include_router(settings_routes.router)
    return TestClient(app)


def _save_preferences(homes, text: str) -> None:
    homes.prefs.parent.mkdir(exist_ok=True)
    homes.prefs.write_bytes(text.encode("utf-8"))


def _copy(client, agent: str) -> str:
    resp = client.put(URL, json={"copy_rules_from": agent})
    assert resp.status_code == 200
    return resp.json()["user_preferences_content"]


@pytest.mark.parametrize("preferences", ["", "Reply in German.\n"], ids=["empty", "filled"])
def test_settings_name_both_files_whatever_the_preferences_hold(preferences, rules, client):
    _save_preferences(rules, preferences)

    listed = client.get(URL).json()["rules_files"]

    assert [(f["agent"], f["name"], f["path"]) for f in listed] == [
        ("claude-code", "Claude Code", str(rules.claude)),
        ("codex", "Codex", str(rules.codex)),
    ]
    assert all(set(f) == {"agent", "name", "path", "tokens"} for f in listed)
    # 39 ASCII characters / 4, rounded up.
    assert listed[1]["tokens"] == 10


def test_settings_never_carry_the_text_of_a_rules_file(rules, client):
    resp = client.get(URL)

    assert len(resp.json()["rules_files"]) == 2
    answer = json.dumps(resp.json(), ensure_ascii=False)
    for line in (CLAUDE_RULES + CODEX_RULES).splitlines():
        assert not line or line not in answer


def test_a_missing_or_blank_rules_file_is_not_named(homes, client):
    homes.codex.write_text(" \n\t\n", encoding="utf-8")

    assert client.get(URL).json()["rules_files"] == []


@pytest.mark.parametrize("agent, text", [
    ("claude-code", CLAUDE_RULES), ("codex", CODEX_RULES)], ids=["claude-code", "codex"])
@pytest.mark.parametrize("before", [None, "", " \n"], ids=["no-file", "empty", "blank"])
def test_empty_preferences_get_the_whole_file(before, agent, text, rules, client):
    if before is not None:
        _save_preferences(rules, before)

    assert _copy(client, agent) == text
    assert rules.prefs.read_bytes() == text.encode("utf-8")
    assert client.get(URL).json()["user_preferences_content"] == text


@pytest.mark.parametrize("raw", [
    CLAUDE_RULES.replace("\n", "\r\n").encode("utf-8"), b"One.\nTwo.\r\n"], ids=["crlf", "mixed"])
def test_the_copy_keeps_the_line_endings_of_the_rules_file(raw, homes, client):
    """The page shows any line ending as ``\\n``; the file keeps its own."""
    homes.claude.write_bytes(raw)
    shown = raw.decode("utf-8").replace("\r\n", "\n")

    assert _copy(client, "claude-code") == shown
    assert homes.prefs.read_bytes() == homes.claude.read_bytes() == raw
    assert client.get(URL).json()["user_preferences_content"] == shown


@pytest.mark.parametrize("stored_path", [False, True], ids=["usual-place", "stored-path"])
def test_existing_preferences_stay_and_are_answered(stored_path, rules, client, data_dir, tmp_path):
    """The old page: its box is empty, another device saved text since."""
    _save_preferences(rules, "Reply in German.\n")
    saved = rules.prefs
    if stored_path:
        saved = tmp_path / "own.md"
        saved.write_bytes(b"Mine.\n")
        raw = json.loads((data_dir / "settings.json").read_text(encoding="utf-8"))
        (data_dir / "settings.json").write_text(
            json.dumps({**raw, "user_preferences_path": str(saved)}), encoding="utf-8")
    before = saved.read_bytes(), rules.prefs.read_bytes()

    assert _copy(client, "claude-code") == before[0].decode("utf-8")
    assert (saved.read_bytes(), rules.prefs.read_bytes()) == before


@pytest.mark.parametrize("change", [
    lambda f: f.unlink(), lambda f: f.write_text("", encoding="utf-8")],
    ids=["deleted", "emptied"])
def test_a_source_gone_since_the_listing_writes_nothing(change, homes, client):
    homes.claude.write_text(CLAUDE_RULES, encoding="utf-8")
    assert len(client.get(URL).json()["rules_files"]) == 1
    change(homes.claude)

    assert _copy(client, "claude-code") == ""
    assert not homes.prefs.exists()


def test_an_unknown_agent_is_refused(rules, client):
    resp = client.put(URL, json={"copy_rules_from": "opencode"})

    assert resp.status_code == 422
    assert not rules.prefs.exists()


def test_codex_gives_the_base_file_never_the_override(rules, client):
    rules.override.write_text("Only for today.\n", encoding="utf-8")

    assert client.get(URL).json()["rules_files"][1]["path"] == str(rules.codex)
    assert _copy(client, "codex") == CODEX_RULES
    assert rules.override.read_text(encoding="utf-8") == "Only for today.\n"


def test_the_empty_check_runs_under_the_settings_lock(rules, client, monkeypatch):
    """A save that lands between the click and the lock is seen."""
    store = settings_routes._settings_store
    real = store.mutate

    def another_device_saves_first(fn):
        _save_preferences(rules, "Saved elsewhere.\n")
        return real(fn)

    monkeypatch.setattr(store, "mutate", another_device_saves_first)

    assert _copy(client, "claude-code") == "Saved elsewhere.\n"
    assert rules.prefs.read_text(encoding="utf-8") == "Saved elsewhere.\n"
