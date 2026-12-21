# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""DeepSeek Harness reads ready only when a message to it would work (1211).

A fresh Mac with dsh installed and no key anywhere read "Ready" and became
the default agent, so the first message failed: the manifest's DeepSeek key
was ``required: false`` and the engine skips optional credentials outright.

dsh is ready when a credential is reachable from a source dsh itself reads
(``@deepseek-ai/dsh-credentials-local``): a key Orbital holds (injected as
``DEEPSEEK_API_KEY``), the daemon's environment, ``$DSH_HOME/.env``, or
anything dsh keeps in ``$DSH_HOME/.credentials.yaml`` that a turn can run on
(a stored key reference, a provider key record, the DeepSeek account
sign-in). With none, it shows the same "needs a key" state every key-based
agent shows and is never picked by Orbital.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from agent_os.agents.manifest import ManifestLoader
from agent_os.agents.registry import AgentRegistry
from agent_os.agents.setup_engine import SetupEngine
from agent_os.agents.setup_types import not_ready, status_ready
from agent_os.daemon_v2.sub_agent_visibility import worker_ready
from tests.unit.keyless_harness import agent_status, build_client, create_project

DSH_MANIFEST = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "agent_os", "agents", "manifests", "dsh.yaml")


@pytest.fixture
def dsh_home(tmp_path, monkeypatch):
    home = tmp_path / "dsh-home"
    home.mkdir()
    monkeypatch.setenv("DSH_HOME", str(home))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_OS_API_KEY", raising=False)
    return home


def _store_file(home, text):
    (home / ".credentials.yaml").write_text(text)


def _dsh_status(tmp_path, *, orbital_key=None):
    """dsh's status from the real manifest and the real credential check;
    only the process-spawning parts (binary lookup, version, handshake) are
    stubbed."""
    registry = AgentRegistry()
    registry.register(ManifestLoader.load(DSH_MANIFEST))
    store = MagicMock()
    store.get.side_effect = lambda k: orbital_key if k == "DEEPSEEK_API_KEY" else None
    engine = SetupEngine(registry, data_dir=str(tmp_path / "data"),
                         credential_store=store)
    engine._version_for = lambda *a, **k: "0.2.2-rc.5"
    engine._handshake_for = lambda *a, **k: {"state": "ok", "detail": None}
    binary = tmp_path / "bin" / "dsh"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    with patch("agent_os.agents.setup_engine.shutil.which", return_value=str(binary)), \
            patch("agent_os.agents.desktop_apps.find_desktop_app", lambda *a, **k: None):
        return engine.check_agent("dsh")


def _ready(status) -> bool:
    return status_ready(status) and worker_ready(status) and status.credentials_configured


# ---------------------------------------------------------------------------
# No key from any source
# ---------------------------------------------------------------------------

def test_no_key_anywhere_is_not_ready_and_names_the_missing_key(tmp_path, dsh_home):
    status = _dsh_status(tmp_path)
    assert status.installed is True
    assert status.credentials_configured is False
    assert status.missing_credentials == ["DEEPSEEK_API_KEY"]
    assert status_ready(status) is False
    assert worker_ready(status) is False
    # The state every key-based agent shows: a key, not a sign-in.
    assert not_ready(status) == {"reason": "key_missing", "detail": None}
    assert any(a.action == "configure_credential" for a in status.setup_actions)


def test_no_dsh_home_at_all_is_not_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "never-created"))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert _ready(_dsh_status(tmp_path)) is False


def test_dsh_records_that_are_not_a_model_credential_do_not_count(tmp_path, dsh_home):
    """DSH Desktop writes a device id and a browser-session secret on first
    launch, signed in or not: neither lets a turn run."""
    _store_file(dsh_home, (
        "version: 1\n"
        "records:\n"
        "  client-connection/browser-session:\n"
        "    kind: grant\n"
        "    payload: {version: 1, secret: s3cr3t}\n"
        "  deepseek-account-platform/device:\n"
        "    kind: grant\n"
        "    payload: {id: dev-1}\n"))
    assert _ready(_dsh_status(tmp_path)) is False


def test_an_env_file_with_another_variable_does_not_count(tmp_path, dsh_home):
    (dsh_home / ".env").write_text("OTHER=1\nDEEPSEEK_API_KEY=\n")
    assert _ready(_dsh_status(tmp_path)) is False


# ---------------------------------------------------------------------------
# Each source dsh really reads
# ---------------------------------------------------------------------------

def test_a_key_given_in_orbital_is_ready(tmp_path, dsh_home):
    status = _dsh_status(tmp_path, orbital_key="sk-orbital")
    assert _ready(status) is True
    assert not_ready(status) is None


def test_a_key_in_the_daemon_environment_is_ready(tmp_path, dsh_home, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")
    assert _ready(_dsh_status(tmp_path)) is True


def test_a_key_saved_in_dsh_is_ready(tmp_path, dsh_home):
    _store_file(dsh_home, "version: 1\nrefs:\n  DEEPSEEK_API_KEY: sk-desktop\n")
    assert _ready(_dsh_status(tmp_path)) is True


def test_a_deepseek_account_sign_in_is_ready(tmp_path, dsh_home):
    """Signed in through DSH Desktop or the dsh CLI, no key given anywhere."""
    _store_file(dsh_home, (
        "version: 1\n"
        "records:\n"
        "  deepseek-account-platform/device:\n"
        "    kind: grant\n"
        "    payload: {id: dev-1}\n"
        "  deepseek-account-platform/default:\n"
        "    kind: grant\n"
        "    payload: {version: 1, token: tok-abc, issuer: deepseek}\n"))
    assert _ready(_dsh_status(tmp_path)) is True


def test_another_provider_key_saved_in_dsh_is_ready(tmp_path, dsh_home):
    """A provider the user set up on DSH Desktop's Models page (pi-ai routes:
    a key reference or a stored key record)."""
    _store_file(dsh_home, "version: 1\nrefs:\n  OPENAI_API_KEY: sk-openai\n")
    assert _ready(_dsh_status(tmp_path)) is True
    _store_file(dsh_home, (
        "version: 1\n"
        "records:\n"
        "  llm-pi-ai/opencode-go:\n"
        "    kind: api-key\n"
        "    key: sk-go\n"))
    assert _ready(_dsh_status(tmp_path)) is True


def test_a_key_in_dsh_home_env_file_is_ready(tmp_path, dsh_home):
    (dsh_home / ".env").write_text("# mine\nexport DEEPSEEK_API_KEY='sk-dotenv'\n")
    assert _ready(_dsh_status(tmp_path)) is True


def test_a_malformed_store_is_not_ready_and_never_logs_its_text(tmp_path, dsh_home, caplog):
    _store_file(dsh_home, "refs: [sk-secret-in-a-broken-file\n")
    assert _ready(_dsh_status(tmp_path)) is False
    assert "sk-secret" not in caplog.text


# ---------------------------------------------------------------------------
# The settings card reads the key field itself, not the agent's verdict
# ---------------------------------------------------------------------------

def test_settings_key_field_after_an_account_sign_in(tmp_path, dsh_home, monkeypatch):
    """Ready through the account sign-in: the key field neither claims a key
    is saved (no Remove for a key Orbital does not hold) nor names dsh as its
    owner (dsh would read a key typed here)."""
    from agent_os.api.routes import settings as settings_routes

    _store_file(dsh_home, (
        "version: 1\nrecords:\n  deepseek-account-platform/default:\n"
        "    kind: grant\n    payload: {version: 1, token: tok-abc}\n"))
    status = _dsh_status(tmp_path)
    monkeypatch.setattr(settings_routes, "_setup_engine",
                        MagicMock(_credential_store=None))
    manifest = ManifestLoader.load(DSH_MANIFEST)
    fields = {c["key"]: c for c in settings_routes._declared_credentials(
        manifest, status.missing_credentials)}
    assert fields["DEEPSEEK_API_KEY"]["configured"] is False
    assert fields["DEEPSEEK_API_KEY"]["stored_by"] is None

    _store_file(dsh_home, "version: 1\nrefs:\n  DEEPSEEK_API_KEY: sk-desktop\n")
    fields = {c["key"]: c for c in settings_routes._declared_credentials(
        manifest, _dsh_status(tmp_path).missing_credentials)}
    assert fields["DEEPSEEK_API_KEY"]["configured"] is True
    assert fields["DEEPSEEK_API_KEY"]["stored_by"] == "DeepSeek Harness"


# ---------------------------------------------------------------------------
# Never Orbital's pick when it cannot answer
# ---------------------------------------------------------------------------

def _keyless_project(tmp_path, statuses):
    tc, _deps = build_client(tmp_path, keyed=False, statuses=statuses)
    ws = tmp_path / "ws"
    ws.mkdir()
    return tc, create_project(tc, ws, name="p1211")


def test_dsh_without_a_key_is_never_the_default_agent(tmp_path, dsh_home):
    dsh = _dsh_status(tmp_path)
    _tc, row = _keyless_project(tmp_path / "a", [
        agent_status("built-in"), dsh, agent_status("codex")])
    assert row["effective_pinned_target"] == "codex"
    # The pin switcher's list leaves it out too.
    assert row["available_workers"] == ["codex"]

    # dsh the only agent on the machine: none is chosen.
    _tc, row = _keyless_project(tmp_path / "b", [agent_status("built-in"), dsh])
    assert row["effective_pinned_target"] is None


def test_dsh_with_a_key_is_picked_again(tmp_path, dsh_home):
    dsh = _dsh_status(tmp_path, orbital_key="sk-orbital")
    _tc, row = _keyless_project(tmp_path / "a", [
        agent_status("built-in"), dsh, agent_status("opencode")])
    assert row["effective_pinned_target"] == "dsh"
    assert row["available_workers"] == ["dsh", "opencode"]
    # Codex still comes first when it is ready (owner, 2026-12-19); dsh stays
    # in the list.
    _tc, row = _keyless_project(tmp_path / "b", [
        agent_status("built-in"), dsh, agent_status("codex")])
    assert row["effective_pinned_target"] == "codex"
    assert row["available_workers"] == ["dsh", "codex"]


def test_a_key_appearing_in_dsh_home_env_file_is_noticed(tmp_path, dsh_home):
    """Spec 200's file lookup re-checks dsh when its dotenv fallback changes,
    as it does for its credentials file: no process, no polling of dsh."""
    registry = AgentRegistry()
    registry.register(ManifestLoader.load(DSH_MANIFEST))
    engine = SetupEngine(registry, data_dir=str(tmp_path / "data"))
    with patch("agent_os.agents.desktop_apps.find_desktop_app", lambda *a, **k: None):
        before = engine._file_mark("dsh")
        (dsh_home / ".env").write_text("DEEPSEEK_API_KEY=sk-dotenv\n")
        assert engine._file_mark("dsh") != before
