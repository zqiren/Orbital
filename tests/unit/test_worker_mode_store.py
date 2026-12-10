"""Per-agent permission mode (2026-12-09): the user's default mode per agent,
stored beside the agent's Settings params under a key no param schema uses,
and the one-time drop of the retired ``permission-mode`` values.

The key is NOT ``permission-mode``: an older build renders that key into argv
(``--orbital-permission-mode <value>``) and its ACP transport refuses any
value but auto/ask, so a new value there would break a downgrade.
"""

import json

from agent_os.daemon_v2.sub_agent_config_store import (
    SCHEMA,
    SESSION_PARAMS,
    SubAgentConfigError,
    SubAgentConfigStore,
    resolve_params,
    validate_session_params,
)


def _store(tmp_path, data=None):
    path = tmp_path / "sub_agent_config.json"
    if data is not None:
        path.write_text(json.dumps(data))
    return SubAgentConfigStore(str(path)), path


class TestRetiredRows:
    def test_claude_code_has_no_permission_mode_param(self):
        assert "permission-mode" not in SCHEMA["claude-code"]

    def test_acp_agents_lose_orbitals_auto_ask_switch(self):
        for slug in ("cursor", "codebuddy", "kimi-code", "minimax-code",
                     "opencode", "copilot-cli", "antigravity"):
            assert "permission-mode" not in SCHEMA[slug], slug

    def test_dsh_keeps_its_own_env_mode(self):
        assert SCHEMA["dsh"]["permission-mode"].env_var == "DSH_PERMISSION_MODE"

    def test_no_orbital_permission_flag_is_rendered(self, tmp_path):
        store, _ = _store(tmp_path)
        for slug in SCHEMA:
            assert "--orbital-permission-mode" not in store.build_extra_args(slug)
        assert "--permission-mode" not in store.build_extra_args("claude-code")


class TestModeKey:
    def test_set_and_get_mode(self, tmp_path):
        store, path = _store(tmp_path)
        store.set_mode("kimi-code", "yolo")
        assert store.get_mode("kimi-code") == "yolo"
        assert json.loads(path.read_text())["kimi-code"]["mode"] == "yolo"
        # A fresh store reads it back.
        assert SubAgentConfigStore(str(path)).get_mode("kimi-code") == "yolo"

    def test_mode_is_not_a_param(self, tmp_path):
        store, _ = _store(tmp_path)
        store.set("claude-code", {"model": "opus"})
        store.set_mode("claude-code", "plan")
        assert store.get("claude-code") == {"model": "opus"}
        assert "--permission-mode" not in store.build_extra_args("claude-code")
        assert resolve_params("claude-code", store) == {"model": "opus"}

    def test_a_settings_save_keeps_the_mode(self, tmp_path):
        store, _ = _store(tmp_path)
        store.set_mode("codex", "full")
        store.set("codex", {"model": "gpt-6-sol"})
        assert store.get_mode("codex") == "full"

    def test_clearing_the_mode(self, tmp_path):
        store, path = _store(tmp_path)
        store.set_mode("codex", "full")
        store.set_mode("codex", None)
        assert store.get_mode("codex") is None
        assert "codex" not in json.loads(path.read_text())

    def test_mode_is_a_conversation_param(self):
        assert "mode" in SESSION_PARAMS
        assert validate_session_params("claude-code", {"mode": "plan"}) == {"mode": "plan"}
        assert validate_session_params("kimi-code", {"mode": "yolo", "model": "k3"}) == {
            "mode": "yolo", "model": "k3"}
        assert validate_session_params("claude-code", {"mode": ""}) == {}

    def test_a_mode_must_be_a_short_word(self):
        import pytest
        with pytest.raises(SubAgentConfigError):
            validate_session_params("claude-code", {"mode": "x" * 300})


class TestUpgradeDrop:
    """Rule 8: the Settings row for Claude Code never applied; its stored
    value is dropped so a forgotten one never takes effect. ACP auto/ask was
    Orbital's own switch: ``auto`` becomes the agent's own resolution, and
    ``ask`` becomes the agent's own asking (factory) mode as the user's pick
    (Orbital's "Ask" for an ACP agent with no list)."""

    def _migrate(self, store):
        import os
        import agent_os.agents as agents_pkg
        from agent_os.agents.registry import AgentRegistry
        reg = AgentRegistry()
        reg.load_directory(os.path.join(os.path.dirname(agents_pkg.__file__), "manifests"))
        return store.migrate_retired_permission_modes(reg.get)

    def test_drops_claude_code_value(self, tmp_path):
        store, path = _store(tmp_path, {"claude-code": {"permission-mode": "plan",
                                                        "model": "opus"}})
        changed = self._migrate(store)
        assert changed
        data = json.loads(path.read_text())
        assert data["claude-code"] == {"model": "opus"}
        assert store.get_mode("claude-code") is None

    def test_ask_maps_to_the_agents_asking_mode(self, tmp_path):
        store, _ = _store(tmp_path, {
            "kimi-code": {"permission-mode": "ask"},
            "copilot-cli": {"permission-mode": "ask"},
            "minimax-code": {"permission-mode": "auto"},
            "antigravity": {"permission-mode": "ask"},
        })
        self._migrate(store)
        assert store.get_mode("kimi-code") == "default"
        assert store.get_mode("copilot-cli") == "off"
        # auto: back to the agent's own resolution (no pick).
        assert store.get_mode("minimax-code") is None
        # No never-ask mode: still the agent's own asking mode, never
        # Orbital's "Allow all" (test_allow_all_entry.py).
        assert store.get_mode("antigravity") == "default"
        for slug in ("kimi-code", "copilot-cli", "minimax-code", "antigravity"):
            assert "permission-mode" not in store.all().get(slug, {})

    def test_backs_up_once_before_the_first_write(self, tmp_path):
        store, path = _store(tmp_path, {"claude-code": {"permission-mode": "plan"}})
        self._migrate(store)
        backups = list(tmp_path.glob("sub_agent_config.json.bak-*"))
        assert len(backups) == 1
        assert json.loads(backups[0].read_text()) == {
            "claude-code": {"permission-mode": "plan"}}

    def test_nothing_to_drop_writes_nothing(self, tmp_path):
        store, path = _store(tmp_path, {"dsh": {"permission-mode": "read-only"},
                                        "codex": {"model": "gpt-6-sol"}})
        before = path.read_text()
        assert not self._migrate(store)
        assert path.read_text() == before
        assert not list(tmp_path.glob("*.bak-*"))

    def test_an_existing_pick_wins_over_a_mapped_ask(self, tmp_path):
        store, _ = _store(tmp_path, {"kimi-code": {"permission-mode": "ask",
                                                   "mode": "plan"}})
        self._migrate(store)
        assert store.get_mode("kimi-code") == "plan"

    def test_older_build_reading_the_new_file(self, tmp_path):
        """What a v0.27.0 store does with the new key: it is an ordinary
        string param there, which its argv/ACP renderers skip (no schema
        row), so a downgrade spawns exactly as before."""
        store, path = _store(tmp_path)
        store.set_mode("kimi-code", "yolo")
        store.set_mode("claude-code", "bypassPermissions")
        raw = json.loads(path.read_text())
        for slug, entry in raw.items():
            for key, value in entry.items():
                assert isinstance(value, str)
                assert key != "permission-mode"


class TestConversationModeOnDisk:
    """The conversation's mode is its own session-meta field
    (``sub_agent_modes``), never inside ``sub_agent_params``: v0.27.0 merges
    ``sub_agent_params`` into a model pick and refuses an unknown key there
    ("'mode' cannot be set per conversation"), so a mode inside it would
    break that build's model picker for the session after a downgrade."""

    def _session(self, tmp_path):
        from agent_os.agent.session import Session
        s = Session.new("sess", str(tmp_path / "ws"))
        s.append({"role": "user", "content": "hi", "source": "user"})
        return s

    def test_mode_round_trips_in_its_own_field(self, tmp_path):
        from agent_os.agent.session import Session
        s = self._session(tmp_path)
        s.set_sub_agent_params("claude-code", {"model": "opus"})
        s.set_sub_agent_mode("claude-code", "plan")
        loaded = Session.load(s._filepath)
        assert loaded.sub_agent_params == {"claude-code": {"model": "opus"}}
        assert loaded.sub_agent_modes == {"claude-code": "plan"}
        with open(s._filepath) as f:
            meta = json.loads(f.readline())
        assert meta["sub_agent_params"] == {"claude-code": {"model": "opus"}}
        assert meta["sub_agent_modes"] == {"claude-code": "plan"}
        s.set_sub_agent_mode("claude-code", None)
        assert Session.load(s._filepath).sub_agent_modes == {}

    def test_the_manager_layers_it_back_and_writes_it_apart(self, tmp_path):
        from unittest.mock import MagicMock
        from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
        s = self._session(tmp_path)
        mgr = SubAgentManager(process_manager=MagicMock(), project_store=MagicMock(
            get_project=MagicMock(return_value={"project_id": "p"})))
        mgr._session_resolver = lambda pid, sid: s
        assert mgr.set_session_params("p", "sess", "kimi-code", {"model": "k3", "mode": "yolo"})
        assert s.sub_agent_params == {"kimi-code": {"model": "k3"}}
        assert s.sub_agent_modes == {"kimi-code": "yolo"}
        fresh = SubAgentManager(process_manager=MagicMock(), project_store=MagicMock(
            get_project=MagicMock(return_value={"project_id": "p"})))
        fresh._session_resolver = lambda pid, sid: s
        assert fresh.session_params("p", "sess", "kimi-code") == {"model": "k3", "mode": "yolo"}
