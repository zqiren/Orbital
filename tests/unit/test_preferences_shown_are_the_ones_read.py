# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Settings shows the preferences file that agents read.

With no ``user_preferences_path`` in settings.json, agents read
``~/orbital/user_preferences.md`` but ``GET /settings`` answered "" for it.
The About You box was empty, and the first edit replaced the whole file.
Reading for Settings, saving, and reading for agents now share one path rule.

The default path is the subject here, so ``home`` points ``~`` at a temp
folder and refuses to go on if that did not work: no test in this file can
reach the real preferences.
"""

from __future__ import annotations

import json
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api.routes import settings as settings_routes
from agent_os.daemon_v2.agent_manager import resolve_user_file_paths
from agent_os.daemon_v2.settings_store import SettingsStore

SAVED = "Reply in German.\nKeep answers short.\n"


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
def home(tmp_path, monkeypatch):
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.setenv("USERPROFILE", str(folder))
    assert os.path.expanduser("~") == str(folder)
    return folder


@pytest.fixture
def default_file(home):
    path = home / "orbital" / "user_preferences.md"
    path.parent.mkdir()
    path.write_text(SAVED, encoding="utf-8")
    return path


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    return folder


@pytest.fixture
def open_settings(data_dir, monkeypatch):
    """Start the settings routes on ``data_dir``; returns (client, store)."""
    def start():
        store = SettingsStore(str(data_dir), card_key_store=_NoKeys())
        monkeypatch.setattr(settings_routes, "_settings_store", store)
        app = FastAPI()
        app.include_router(settings_routes.router)
        return TestClient(app), store
    return start


def _url() -> str:
    return next(r.path for r in settings_routes.router.routes
                if r.path.endswith("/settings") and "GET" in r.methods)


def _shown(client) -> str:
    resp = client.get(_url())
    assert resp.status_code == 200
    return resp.json()["user_preferences_content"]


def _type_at_the_end(client, text: str) -> None:
    """What the About You box does: sends all it shows, plus the new text."""
    resp = client.put(_url(),
                      json={"user_preferences_content": _shown(client) + text})
    assert resp.status_code == 200


def _agents_read(store) -> str:
    return resolve_user_file_paths(store.get())[0]


@pytest.mark.parametrize("settings_json", [
    None,                              # settings gone, preferences kept
    "{}",                              # never saved from Settings
    '{"user_preferences_path": ""}',
    '{"credential_cards": [], ',       # damaged: moved aside, starts fresh
], ids=["no-file", "no-path", "empty-path", "damaged"])
def test_no_stored_path_shows_the_file_agents_read(
        settings_json, data_dir, default_file, open_settings):
    if settings_json is not None:
        (data_dir / "settings.json").write_text(settings_json, encoding="utf-8")
    client, store = open_settings()

    assert _agents_read(store) == str(default_file)
    assert _shown(client) == SAVED


def test_an_edit_with_no_stored_path_keeps_the_existing_text(
        default_file, open_settings):
    client, _store = open_settings()

    _type_at_the_end(client, "Use metric units.\n")

    assert default_file.read_text(encoding="utf-8") == SAVED + "Use metric units.\n"


def test_a_stored_path_wins_over_the_default(
        tmp_path, data_dir, default_file, open_settings):
    own = tmp_path / "own.md"
    own.write_text("Mine.\n", encoding="utf-8")
    (data_dir / "settings.json").write_text(
        json.dumps({"user_preferences_path": str(own)}), encoding="utf-8")
    client, store = open_settings()

    assert _agents_read(store) == str(own)
    assert _shown(client) == "Mine.\n"
    _type_at_the_end(client, "More.\n")

    assert own.read_text(encoding="utf-8") == "Mine.\nMore.\n"
    assert default_file.read_text(encoding="utf-8") == SAVED


def test_no_preferences_file_is_an_empty_box_and_the_first_save_creates_it(
        home, open_settings):
    client, store = open_settings()
    assert _shown(client) == ""

    _type_at_the_end(client, "Hello.\n")

    assert _shown(client) == "Hello.\n"
    assert _agents_read(store) == str(home / "orbital" / "user_preferences.md")
