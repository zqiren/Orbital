# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""2026-12-08: changing a card's model through ``PUT /settings/cards/{id}``
left its automatic name ("<Provider> · <model>") on the old model. The model
picker in a project shows the card's name, so the change looked like it had
not been applied. The automatic name now follows the model; a name the user
typed is kept."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.daemon_v2.project_store import ProjectStore
from agent_os.daemon_v2.settings_store import SettingsStore


class _Keys:
    """In-memory per-card key store (a Keychain stand-in)."""

    def __init__(self):
        self.keys: dict[str, str] = {}

    def get(self, card_id):
        return self.keys.get(card_id)

    def set(self, card_id, key):
        if not key:
            self.keys.pop(card_id, None)
            return {"source": "none"}
        self.keys[card_id] = key
        return {"source": "keychain"}

    def delete(self, card_id):
        self.keys.pop(card_id, None)

    def source(self, card_id):
        return "keychain" if card_id in self.keys else "none"

    def get_legacy(self):
        return None

    def delete_legacy(self):
        return None


@pytest.fixture(autouse=True)
def _no_env_key(monkeypatch):
    monkeypatch.delenv("AGENT_OS_API_KEY", raising=False)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    from agent_os.api.routes import settings as settings_routes
    store = SettingsStore(data_dir=str(tmp_path / "data"),
                          card_key_store=_Keys(), migrate=False)
    projects = ProjectStore(str(tmp_path / "data"))
    settings_routes.configure(store, project_store=projects)
    monkeypatch.setattr(settings_routes, "_refresh_agents_in_background", lambda *a: None)
    monkeypatch.setattr(settings_routes, "_model_provider_slugs", lambda: [])

    async def passed(candidate, key):
        return {"ok": True}

    monkeypatch.setattr(settings_routes, "_store_only_if_passed", passed)
    app = FastAPI()
    app.include_router(settings_routes.router)
    return TestClient(app), store


def _card(store, **kw):
    return store.create_card(provider="deepseek", model="deepseek-chat",
                             api_key="sk-abcdefgh12345678", **kw)


def test_automatic_name_follows_a_model_change(env):
    client, store = env
    card = _card(store)
    assert card.name == "DeepSeek · deepseek-chat"

    r = client.put(f"/api/v2/settings/cards/{card.id}", json={"model": "deepseek-reasoner"})

    assert r.status_code == 200, r.text
    saved = store.get_card(card.id)
    assert saved.model == "deepseek-reasoner"
    assert saved.name == "DeepSeek · deepseek-reasoner"
    assert r.json()["card"]["name"] == "DeepSeek · deepseek-reasoner"


def test_a_name_left_on_an_older_model_is_repaired_by_the_next_change(env):
    """Cards edited before this fix carry "<Provider> · <an older model>"."""
    client, store = env
    card = _card(store)
    store.update_card(card.id, model="deepseek-reasoner")  # name stays stale
    assert store.get_card(card.id).name == "DeepSeek · deepseek-chat"

    r = client.put(f"/api/v2/settings/cards/{card.id}", json={"model": "deepseek-chat"})
    assert r.status_code == 200, r.text
    r = client.put(f"/api/v2/settings/cards/{card.id}", json={"model": "deepseek-reasoner"})
    assert r.status_code == 200, r.text

    assert store.get_card(card.id).name == "DeepSeek · deepseek-reasoner"


def test_a_name_the_user_typed_is_kept(env):
    client, store = env
    card = _card(store, name="Work account")

    r = client.put(f"/api/v2/settings/cards/{card.id}", json={"model": "deepseek-reasoner"})

    assert r.status_code == 200, r.text
    assert store.get_card(card.id).name == "Work account"


def test_a_name_sent_with_the_model_wins(env):
    client, store = env
    card = _card(store)

    r = client.put(f"/api/v2/settings/cards/{card.id}",
                   json={"model": "deepseek-reasoner", "name": "Mine"})

    assert r.status_code == 200, r.text
    assert store.get_card(card.id).name == "Mine"
