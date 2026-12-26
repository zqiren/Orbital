"""The composer pill's mode pick, through the routes (2026-12-09).

A pick applies to this conversation and becomes the user's default for that
agent in every project (``~/.orbital/sub_agent_config.json`` key ``mode``),
never the project's. Each agent's Settings entry carries its own mode list
for the pill; an agent with no modes (Pi) carries none.
"""

from __future__ import annotations

import json
import os

import pytest


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    os.makedirs(str(tmp_path / "home"), exist_ok=True)
    from fastapi.testclient import TestClient
    from agent_os.api.app import create_app
    from agent_os.api.routes import settings as settings_routes
    app = create_app(data_dir=str(tmp_path / "data"))

    async def _no_live(*_a, **_k):
        return None
    monkeypatch.setattr(settings_routes, "_claude_live_models", _no_live)
    monkeypatch.setattr(settings_routes, "_codex_live_models", _no_live)
    return TestClient(app)


def _project(client, tmp_path, name="pm"):
    ws = str(tmp_path / f"ws-{name}")
    os.makedirs(ws, exist_ok=True)
    resp = client.post("/api/v2/projects", json={
        "name": name, "workspace": ws, "model": "gpt-4", "api_key": "test-key"})
    assert resp.status_code == 201, resp.text
    return resp.json()["project_id"]


def _config_file(tmp_path):
    path = tmp_path / "home" / ".orbital" / "sub_agent_config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def test_a_pick_is_the_conversations_and_the_agents_default(client, tmp_path):
    pid = _project(client, tmp_path)
    r = client.patch(f"/api/v2/agents/{pid}/sessions/s1/sub-agent-params",
                     json={"slug": "claude-code", "mode": "default"})
    assert r.status_code == 200, r.text
    assert r.json()["params"] == {"mode": "default"}
    assert client.get(f"/api/v2/agents/{pid}/sessions/s1/sub-agent-params"
                      ).json()["params"]["claude-code"] == {"mode": "default"}
    # The agent's default across projects …
    assert _config_file(tmp_path)["claude-code"]["mode"] == "default"
    # … never the project's.
    project = client.get(f"/api/v2/projects/{pid}").json()
    assert "claude-code" not in (project.get("sub_agent_params") or {})


def test_a_pick_with_no_session_is_the_agents_default(client, tmp_path):
    pid = _project(client, tmp_path)
    r = client.patch(f"/api/v2/agents/{pid}/sub-agent-params",
                     json={"slug": "codex", "mode": "full"})
    assert r.status_code == 200, r.text
    assert _config_file(tmp_path)["codex"]["mode"] == "full"
    assert client.get(f"/api/v2/agents/{pid}/sub-agent-params").json()["params"] == {}


def test_a_mode_the_agent_does_not_have_is_refused(client, tmp_path):
    pid = _project(client, tmp_path)
    r = client.patch(f"/api/v2/agents/{pid}/sessions/s1/sub-agent-params",
                     json={"slug": "claude-code", "mode": "yolo"})
    assert r.status_code == 400
    assert "claude-code" not in _config_file(tmp_path)


def test_a_model_pick_leaves_the_mode_alone(client, tmp_path):
    pid = _project(client, tmp_path)
    path = f"/api/v2/agents/{pid}/sessions/s1/sub-agent-params"
    client.patch(path, json={"slug": "claude-code", "mode": "plan"})
    r = client.patch(path, json={"slug": "claude-code", "model": "opus"})
    assert r.json()["params"] == {"mode": "plan", "model": "opus"}
    project = client.get(f"/api/v2/projects/{pid}").json()
    assert project["sub_agent_params"]["claude-code"] == {"model": "opus"}


def test_settings_entries_carry_each_agents_own_modes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import agent_os.agents.permission_modes as pm
    from agent_os.agents.registry import AgentRegistry
    import agent_os.agents as pkg
    reg = AgentRegistry()
    reg.load_directory(os.path.join(os.path.dirname(pkg.__file__), "manifests"))
    monkeypatch.setattr(pm, "claude_saved_default", lambda ws: None)
    monkeypatch.setattr(pm, "codex_saved_default", lambda home=None: None)

    claude = pm.pill_entry(reg.get("claude-code"))
    assert [m["name"] for m in claude["modes"]] == [
        "Manual", "Accept edits", "Plan", "Auto", "Bypass Permissions"]
    assert claude["default"] == "auto"
    assert [m for m in claude["modes"] if m.get("risky")] == [
        {"id": "bypassPermissions", "name": "Bypass Permissions", "risky": True}]
    codex = pm.pill_entry(reg.get("codex"), user_default="read-only")
    assert codex["default"] == "read-only"
    assert codex["modes"][0]["hint"].startswith("Codex can read files")
    assert pm.pill_entry(reg.get("pi")) is None
    # An ACP agent: the list its last session advertised, else no pill.
    assert pm.pill_entry(reg.get("kimi-code")) is None
    seen = {"modes": [{"id": "default", "name": "Default"}, {"id": "yolo", "name": "YOLO"}],
            "fresh_mode": "default"}
    kimi = pm.pill_entry(reg.get("kimi-code"), remembered=seen)
    assert kimi["default"] == "yolo"
    assert kimi["modes"][1].get("risky") is True
    # The user set Kimi's own default: that is where it starts.
    kimi = pm.pill_entry(reg.get("kimi-code"), remembered={**seen, "fresh_mode": "yolo"})
    assert kimi["default"] == "yolo"
    agy = pm.pill_entry(reg.get("antigravity"), remembered={
        "modes": [{"id": "default", "name": "Default"}, {"id": "plan", "name": "Plan"}],
        "fresh_mode": "default"})
    # No never-ask mode of its own: Orbital's "Allow all", last.
    assert agy["default"] == pm.ALLOW_ALL
    assert agy["modes"][-1]["id"] == pm.ALLOW_ALL


def test_the_route_entry_is_additive(client):
    entries = client.get("/api/v2/settings/sub-agents").json()
    by_slug = {e["slug"]: e for e in entries}
    assert by_slug["pi"]["permission_modes"] is None
    assert by_slug["claude-code"]["permission_modes"]["modes"][0]["id"] == "default"
    # The retired param is gone from Settings.
    assert "permission-mode" not in by_slug["claude-code"]["param_schema"]


def test_the_entry_says_where_the_agent_starts_without_a_pick(client, tmp_path, monkeypatch):
    """The composer highlights a mode other than ``initial``; a pick moves
    ``default`` (it is remembered for the agent) and must not move that."""
    import agent_os.agents.permission_modes as pm
    monkeypatch.setattr(pm, "claude_saved_default", lambda ws: None)

    def entry():
        rows = {e["slug"]: e for e in client.get("/api/v2/settings/sub-agents").json()}
        return rows["claude-code"]["permission_modes"]

    assert (entry()["default"], entry()["initial"]) == ("auto", "auto")
    pid = _project(client, tmp_path)
    r = client.patch(f"/api/v2/agents/{pid}/sessions/s1/sub-agent-params",
                     json={"slug": "claude-code", "mode": "plan"})
    assert r.status_code == 200, r.text
    assert (entry()["default"], entry()["initial"]) == ("plan", "auto")


def test_orbitals_own_entries_are_valid_picks_only_where_offered(client, tmp_path):
    """"Allow all" / "Ask" (Orbital's entries) for an ACP agent with no list
    of its own; never for an agent with a never-ask mode of its own."""
    from agent_os.agents.permission_modes import ALLOW_ALL, ASK
    pid = _project(client, tmp_path)
    path = f"/api/v2/agents/{pid}/sessions/s1/sub-agent-params"
    for mode in (ASK, ALLOW_ALL):
        r = client.patch(path, json={"slug": "cursor", "mode": mode})
        assert r.status_code == 200, r.text
        assert _config_file(tmp_path)["cursor"]["mode"] == mode
    r = client.patch(path, json={"slug": "claude-code", "mode": ALLOW_ALL})
    assert r.status_code == 400
    r = client.patch(path, json={"slug": "cursor", "mode": "plan"})
    assert r.status_code == 400
    entries = {e["slug"]: e for e in client.get("/api/v2/settings/sub-agents").json()}
    cursor = entries["cursor"]["permission_modes"]
    assert [m["id"] for m in cursor["modes"]] == [ASK, ALLOW_ALL]
    assert cursor["default"] == ALLOW_ALL
