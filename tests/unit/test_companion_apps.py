# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Companion apps: a vendor desktop app with no agent CLI inside.

Kimi Code and MiniMax Code ship desktop apps whose agent is compiled into the
app (Kimi: app.asar; MiniMax: only an ``mcode-tools`` connector helper), so
Orbital cannot drive them. Their presence is still a signal: the user has the
product and is signed in (the CLI reads the same ``~/.kimi-code`` /
``~/.minimax`` state), and only the command-line part is missing. The card
says so; the agent never reads "installed" because of the app alone.

Identifiers were read off real installs on 2026-11-19: Kimi Code 1.0.4
(``com.kimi.code.desktop``) and MiniMax Code 3.1.1 (``com.minimax.agent``).
"""

from __future__ import annotations

import os
from unittest.mock import patch

from agent_os.agents.desktop_apps import (
    CompanionApp,
    CompanionAppHit,
    DesktopAppPlatform,
    find_companion_app,
    parse_companion_apps,
)
from agent_os.agents.manifest import (
    AgentManifest,
    ManifestLoader,
    ManifestRuntime,
    ManifestSetup,
)
from agent_os.agents.registry import AgentRegistry
from agent_os.agents.setup_engine import SetupEngine
from agent_os.agents.setup_types import AgentSetupStatus, status_ready

HOME = "/Users/u"
MANIFESTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "agent_os", "agents", "manifests")


def _kimi_app(**mac_over) -> CompanionApp:
    mac = DesktopAppPlatform(bundle_ids=["com.kimi.code.desktop"],
                             app_names=["Kimi Code.app"])
    for k, v in mac_over.items():
        setattr(mac, k, v)
    win = DesktopAppPlatform(display_names=["Vendor App"],
                             install_dirs=["%LOCALAPPDATA%\\Programs\\Vendor App"])
    return CompanionApp(label="Kimi Code", platforms={"macos": mac, "windows": win})


def _plists(table):
    return lambda app_path: table.get(app_path)


# ---------------------------------------------------------------------------
# Manifest schema
# ---------------------------------------------------------------------------

def test_parse_needs_an_identity_not_an_executable():
    apps = parse_companion_apps([
        {"label": "Kimi Code",
         "macos": {"bundle_ids": ["com.kimi.code.desktop"],
                   "app_names": ["Kimi Code.app"]}},
        {"label": "No identity", "macos": {}},     # nothing to find it by
        {"macos": {"bundle_ids": ["x"]}},           # no label
        "junk",
    ])
    assert [a.label for a in apps] == ["Kimi Code", "No identity"]
    assert apps[0].platforms["macos"].bundle_ids == ["com.kimi.code.desktop"]
    assert apps[0].platforms["macos"].app_names == ["Kimi Code.app"]
    assert apps[1].platforms == {}
    assert parse_companion_apps(None) == []


def test_kimi_and_minimax_manifests_declare_their_apps_as_companions():
    expected = {
        "kimi-code.yaml": ("Kimi Code", "com.kimi.code.desktop", "Kimi Code.app"),
        "minimax-code.yaml": ("MiniMax Code", "com.minimax.agent", "MiniMax Code.app"),
    }
    for filename, (label, bundle_id, app_name) in expected.items():
        manifest = ManifestLoader.load(os.path.join(MANIFESTS, filename))
        [app] = manifest.setup.companion_apps
        assert app.label == label
        assert app.platforms["macos"].bundle_ids == [bundle_id]
        assert app.platforms["macos"].app_names == [app_name]
        # Not a desktop app Orbital can drive: there is no CLI inside.
        assert manifest.setup.desktop_apps == []
        # Windows identifiers are unverified, so none are declared.
        assert "windows" not in app.platforms


def test_a_manifest_without_companions_parses_to_an_empty_list():
    manifest = ManifestLoader.load(os.path.join(MANIFESTS, "codex.yaml"))
    assert manifest.setup.companion_apps == []


# ---------------------------------------------------------------------------
# Finding the app (macOS through the mdfind / read_plist seams)
# ---------------------------------------------------------------------------

def test_found_by_bundle_id_with_its_version():
    app = "/Users/u/Tools/Kimi.app"
    hit = find_companion_app(
        _kimi_app(), "macos", home=HOME,
        mdfind=lambda bid: [app] if bid == "com.kimi.code.desktop" else [],
        read_plist=_plists({app: {"CFBundleIdentifier": "com.kimi.code.desktop",
                                  "CFBundleShortVersionString": "1.0.4"}}),
    )
    assert hit == CompanionAppHit(label="Kimi Code", app_path=app, version="1.0.4")


def test_name_fallback_still_checks_identity():
    real = "/Applications/Kimi Code.app"
    hit = find_companion_app(
        _kimi_app(), "macos", home=HOME, mdfind=lambda bid: [],
        read_plist=_plists({real: {"CFBundleIdentifier": "com.kimi.code.desktop"}}),
    )
    assert hit is not None and hit.app_path == real and hit.version is None

    impostor = find_companion_app(
        _kimi_app(), "macos", home=HOME, mdfind=lambda bid: [],
        read_plist=_plists({real: {"CFBundleIdentifier": "com.example.other"}}),
    )
    assert impostor is None


def test_a_mounted_dmg_or_the_trash_is_not_an_install():
    dmg = "/Volumes/Kimi Code/Kimi Code.app"
    trash = "/Users/u/.Trash/Kimi Code.app"
    info = {"CFBundleIdentifier": "com.kimi.code.desktop"}
    hit = find_companion_app(
        _kimi_app(app_names=[]), "macos", home=HOME,
        mdfind=lambda bid: [dmg, trash],
        read_plist=_plists({dmg: info, trash: info}),
    )
    assert hit is None


def test_no_app_means_no_hit():
    assert find_companion_app(_kimi_app(), "macos", home=HOME,
                              mdfind=lambda bid: [],
                              read_plist=lambda p: None) is None


def test_no_spec_for_this_os_means_no_hit():
    assert find_companion_app(_kimi_app(), "linux") is None


def test_a_failing_seam_never_raises():
    def boom(_):
        raise RuntimeError("spotlight exploded")
    assert find_companion_app(_kimi_app(), "macos", home=HOME, mdfind=boom) is None


# ---------------------------------------------------------------------------
# Windows (any host, through the registry seam)
# ---------------------------------------------------------------------------

def test_windows_install_location_from_the_uninstall_registry():
    location = "C:\\Users\\u\\AppData\\Local\\Programs\\Vendor App"
    hit = find_companion_app(
        _kimi_app(), "windows", env={},
        registry_entries=lambda: [
            {"DisplayName": "Something Else", "InstallLocation": "C:\\x"},
            {"DisplayName": "Vendor App 1.0.4", "InstallLocation": location,
             "DisplayVersion": "1.0.4"},
        ],
        is_dir=lambda p: p == location,
    )
    assert hit == CompanionAppHit(label="Kimi Code", app_path=location, version="1.0.4")


def test_windows_default_dir_and_a_missing_dir():
    env = {"LOCALAPPDATA": "C:\\Users\\u\\AppData\\Local"}
    expected = "C:\\Users\\u\\AppData\\Local\\Programs\\Vendor App"
    hit = find_companion_app(_kimi_app(), "windows", env=env,
                             registry_entries=lambda: [],
                             is_dir=lambda p: p == expected)
    assert hit is not None and hit.app_path == expected
    assert find_companion_app(_kimi_app(), "windows", env=env,
                              registry_entries=lambda: [],
                              is_dir=lambda p: False) is None


# ---------------------------------------------------------------------------
# Setup status: reported only while the CLI is missing; never "installed"
# ---------------------------------------------------------------------------

def _manifest(companions=True) -> AgentManifest:
    apps = [_kimi_app()] if companions else []
    return AgentManifest(
        manifest_version="1", name="Kimi Code", slug="kimi-code", description="",
        author="", version="1.0.0",
        runtime=ManifestRuntime(adapter="cli", command="kimi", transport="acp-sdk",
                                mode="pipe", args=["acp"]),
        setup=ManifestSetup(companion_apps=apps,
                            install_command="npm install -g @moonshot-ai/kimi-code"),
    )


def _engine(manifest, tmp_path):
    registry = AgentRegistry()
    registry.register(manifest)
    return SetupEngine(registry, data_dir=str(tmp_path / "data"))


def _companion(app_path):
    calls = []

    def _find(app, os_name, **_kw):
        calls.append(app.label)
        if app_path is None:
            return None
        return CompanionAppHit(label=app.label, app_path=app_path, version="1.0.4")
    return patch("agent_os.agents.desktop_apps.find_companion_app", _find), calls


def _no_cli():
    return patch("agent_os.agents.setup_engine.shutil.which", return_value=None)


def _exe(tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\necho 2.1.1\n")
    path.chmod(0o755)
    return str(path)


def test_app_found_and_cli_missing_is_reported_but_not_installed(tmp_path):
    engine = _engine(_manifest(), tmp_path)
    fake, _calls = _companion("/Applications/Kimi Code.app")
    with fake, _no_cli(), patch.object(engine, "_run_check_command", return_value=None), \
            patch("agent_os.agents.setup_engine.detect_os", return_value="macos"):
        status = engine.check_agent("kimi-code", handshake_wait=0)
    assert status.installed is False
    assert status.binary_path is None
    assert status_ready(status) is False   # the pin list and dispatch gate read this
    assert engine.companion_app("kimi-code") == {
        "label": "Kimi Code", "app_path": "/Applications/Kimi Code.app",
        "app_version": "1.0.4"}


def test_cli_present_reports_no_companion_and_does_not_look(tmp_path):
    cli = _exe(tmp_path, "bin/kimi")
    engine = _engine(_manifest(), tmp_path)
    fake, calls = _companion("/Applications/Kimi Code.app")
    with fake, patch("agent_os.agents.setup_engine.shutil.which", return_value=cli), \
            patch.object(engine, "_handshake_for", return_value={"state": "ok", "detail": None}), \
            patch("agent_os.agents.setup_engine.detect_os", return_value="macos"):
        status = engine.check_agent("kimi-code", handshake_wait=0)
    assert status.installed is True
    assert engine.companion_app("kimi-code") is None
    assert calls == []


def test_installing_the_cli_later_clears_the_companion(tmp_path):
    cli = _exe(tmp_path, "bin/kimi")
    engine = _engine(_manifest(), tmp_path)
    fake, _ = _companion("/Applications/Kimi Code.app")
    with fake, patch("agent_os.agents.setup_engine.detect_os", return_value="macos"), \
            patch.object(engine, "_run_check_command", return_value=None), \
            patch.object(engine, "_handshake_for", return_value={"state": "ok", "detail": None}):
        with _no_cli():
            engine.check_agent("kimi-code", handshake_wait=0)
        assert engine.companion_app("kimi-code") is not None
        with patch("agent_os.agents.setup_engine.shutil.which", return_value=cli):
            engine.check_agent("kimi-code", handshake_wait=0)
    assert engine.companion_app("kimi-code") is None


def test_no_app_and_no_cli_reports_nothing(tmp_path):
    engine = _engine(_manifest(), tmp_path)
    fake, _ = _companion(None)
    with fake, _no_cli(), patch.object(engine, "_run_check_command", return_value=None), \
            patch("agent_os.agents.setup_engine.detect_os", return_value="macos"):
        status = engine.check_agent("kimi-code", handshake_wait=0)
    assert status.installed is False
    assert engine.companion_app("kimi-code") is None


def test_an_agent_without_companions_never_looks(tmp_path):
    engine = _engine(_manifest(companions=False), tmp_path)
    fake, calls = _companion("/Applications/Kimi Code.app")
    with fake, _no_cli(), patch.object(engine, "_run_check_command", return_value=None):
        engine.check_agent("kimi-code", handshake_wait=0)
    assert calls == []
    assert engine.companion_app("kimi-code") is None


# ---------------------------------------------------------------------------
# GET /settings/sub-agents payload
# ---------------------------------------------------------------------------

def _status(installed):
    return AgentSetupStatus(
        slug="kimi-code", name="Kimi Code", installed=installed,
        binary_path="/opt/homebrew/bin/kimi" if installed else None,
        version=None, dependencies_met=True, missing_dependencies=[],
        credentials_configured=True, missing_credentials=[])


def test_status_entry_carries_the_companion_only_while_the_cli_is_missing(tmp_path, monkeypatch):
    from agent_os.api.routes import settings as settings_routes

    manifest = ManifestLoader.load(os.path.join(MANIFESTS, "kimi-code.yaml"))
    registry = AgentRegistry()
    registry.register(manifest)
    engine = SetupEngine(registry, data_dir=str(tmp_path))
    engine._companion_hits["kimi-code"] = {
        "label": "Kimi Code", "app_path": "/Applications/Kimi Code.app",
        "app_version": "1.0.4"}
    monkeypatch.setattr(settings_routes, "_setup_engine", engine)
    monkeypatch.setattr(settings_routes, "_sub_agent_config_store", None)

    entry = settings_routes._build_sub_agent_status_entry(_status(False))
    assert entry["companion_app"] == {
        "label": "Kimi Code", "app_path": "/Applications/Kimi Code.app",
        "app_version": "1.0.4"}
    assert entry["installed"] is False and entry["ready"] is False
    # The driveable-desktop-app field is untouched: there is nothing to download.
    assert entry["desktop_app"] is None

    installed = settings_routes._build_sub_agent_status_entry(_status(True))
    assert installed["companion_app"] is None
