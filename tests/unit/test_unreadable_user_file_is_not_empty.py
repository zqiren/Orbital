# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A preferences or user-memory file that cannot be read is not an empty file.

``GET /settings`` answered "" for one, so its box was empty and editable and
the first edit replaced the file. The answer is now null for that field alone:
the rest of the settings (credential cards, the setup check) must keep loading.
A save of that field is refused; other settings in the same save are stored.

The files are write-only (mode 0200): reading fails while writing would work.
Every home the code can look in is a temp folder, and ``homes`` refuses to go
on if one is not.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api.routes import settings as settings_routes
from agent_os.daemon_v2.settings_store import SettingsStore, resolve_preferences_path
from agent_os.onboarding import history_paths

URL = "/api/v2/settings"
TEXT = "Reply in German.\n"
FIELDS = {"user_preferences_content": "user_preferences.md",
          "user_memory_content": "user_memory.md"}

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="file modes do not stop this user from reading")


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
    claude, codex, orbital = home / ".claude", home / ".codex", home / "orbital"
    for folder in (claude, codex, orbital):
        folder.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", str(home))
    monkeypatch.setenv("ORBITAL_CODEX_HOME", str(codex))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude))
    assert history_paths.claude_dir() == str(claude)
    assert history_paths.codex_dir() == str(codex)
    assert resolve_preferences_path(None) == str(orbital / "user_preferences.md")
    return SimpleNamespace(orbital=orbital, claude=claude / "CLAUDE.md")


@pytest.fixture
def client(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    store = SettingsStore(str(data), card_key_store=_NoKeys())
    monkeypatch.setattr(settings_routes, "_settings_store", store)
    app = FastAPI()
    app.include_router(settings_routes.router)
    # A failing route answers 500, as it does to the page.
    return TestClient(app, raise_server_exceptions=False)


def _write_only(path) -> None:
    path.write_text(TEXT, encoding="utf-8")
    path.chmod(0o200)
    with pytest.raises(PermissionError):
        path.read_bytes()


def _on_disk(path) -> str:
    path.chmod(0o600)
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("field", FIELDS)
def test_settings_still_load_and_only_that_field_is_not_loaded(field, homes, client):
    other = next(f for f in FIELDS if f != field)
    _write_only(homes.orbital / FIELDS[field])
    (homes.orbital / FIELDS[other]).write_text("Other.\n", encoding="utf-8")

    resp = client.get(URL)

    assert resp.status_code == 200
    assert resp.json()["credential_cards"] == []
    assert resp.json()[other] == "Other.\n"
    assert resp.json()[field] is None


@pytest.mark.parametrize("field", FIELDS)
def test_a_save_is_refused_and_the_rest_of_it_is_stored(field, homes, client):
    other = next(f for f in FIELDS if f != field)
    path = homes.orbital / FIELDS[field]
    _write_only(path)

    resp = client.put(URL, json={field: "x", other: "Other.\n", "scratch_workspace": "/s"})

    assert _on_disk(path) == TEXT
    assert resp.status_code == 500
    stored = client.get(URL).json()
    assert (stored["scratch_workspace"], stored[other]) == ("/s", "Other.\n")


def test_copying_an_agents_rules_does_not_replace_unreadable_preferences(homes, client):
    homes.claude.write_text("Use metric units.\n", encoding="utf-8")
    path = homes.orbital / "user_preferences.md"
    _write_only(path)

    resp = client.put(URL, json={"copy_rules_from": "claude-code"})

    assert _on_disk(path) == TEXT
    assert resp.status_code == 500


@pytest.mark.parametrize("field", FIELDS)
def test_other_settings_save_while_the_file_is_unreadable(field, homes, client):
    _write_only(homes.orbital / FIELDS[field])

    resp = client.put(URL, json={"scratch_workspace": "/s"})

    assert resp.status_code == 200
    assert resp.json()["scratch_workspace"] == "/s"


@pytest.mark.parametrize("field", FIELDS)
def test_a_missing_file_is_empty_and_a_save_creates_it(field, homes, client):
    assert client.get(URL).json()[field] == ""

    assert client.put(URL, json={field: TEXT}).json()[field] == TEXT

    assert _on_disk(homes.orbital / FIELDS[field]) == TEXT
