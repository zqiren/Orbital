# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Default-autonomy + sub-agent-elevation invariants.

Covers Tasks 1-4 in TASK-approval-ux-autonomy-default-settings-cleanup.md:

- New projects default to HANDS_OFF, not CHECK_IN.
- The project's autonomy preset applies to the management agent only. Workers
  run on their own permission modes (2026-12-09): no transport takes an
  autonomy, and the start path hands it the agent's own mode instead.
- The management agent's resolution path still reads the project's autonomy.
- Existing CHECK_IN / SUPERVISED projects are not migrated by the new default.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from unittest.mock import MagicMock

from agent_os.agent.prompt_builder import Autonomy
from agent_os.agent.transports.sdk_transport import SDKTransport
from agent_os.daemon_v2 import sub_agent_manager as sub_agent_manager_module
from agent_os.api import app as app_module
from agent_os.api.routes import agents_v2 as agents_v2_module


# ---------------------------------------------------------------------------
# Test 1 — scratch project default is HANDS_OFF
# ---------------------------------------------------------------------------

def test_scratch_project_defaults_to_hands_off(tmp_path):
    """`_ensure_scratch_project` creates Quick Tasks with autonomy="hands_off"."""
    project_store = MagicMock()
    project_store.find_scratch_project.return_value = None
    settings_store = MagicMock()
    settings_store.get.return_value = MagicMock(scratch_workspace=str(tmp_path))

    app_module._ensure_scratch_project(project_store, settings_store, str(tmp_path))

    project_store.create_project.assert_called_once()
    payload = project_store.create_project.call_args.args[0]
    assert payload["autonomy"] == "hands_off", (
        f"scratch project must default to hands_off, got {payload['autonomy']!r}"
    )
    assert payload["is_scratch"] is True


def test_new_project_api_defaults_to_hands_off():
    """The /api/v2/projects POST handler defaults autonomy to "hands_off".

    Verified statically — the route does ``"autonomy": req.autonomy or
    "hands_off"`` at agents_v2.py:399, so any create request with no explicit
    autonomy field lands as hands_off in the project store.
    """
    source = inspect.getsource(agents_v2_module)
    assert '"autonomy": req.autonomy or "hands_off"' in source, (
        "create-project route no longer defaults to hands_off — please "
        "verify the API hasn't regressed to check_in or supervised"
    )


# ---------------------------------------------------------------------------
# Test 2 — workers take their own permission mode, never the project autonomy
# ---------------------------------------------------------------------------

def test_no_worker_transport_takes_an_autonomy():
    from agent_os.agent.transports.acp_sdk_transport import ACPSDKTransport
    from agent_os.agent.transports.codex_transport import CodexTransport
    for cls in (SDKTransport, CodexTransport, ACPSDKTransport):
        params = inspect.signature(cls.__init__).parameters
        assert "autonomy" not in params, cls.__name__
        assert "permission_mode" in params and "mode_spec" in params, cls.__name__


def test_the_start_path_reads_no_project_autonomy_for_the_worker():
    """The spawn hands the transport the conversation's / agent's mode pick;
    nothing in _start_from_registry reads the project's autonomy."""
    src = inspect.getsource(sub_agent_manager_module.SubAgentManager._start_from_registry)
    assert "Autonomy." not in src
    assert 'project.get("autonomy"' not in src
    assert "permission_mode=permission_mode" in src


def test_resolve_transport_passes_the_mode_and_the_manifests_list():
    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
    mgr = SubAgentManager(process_manager=MagicMock(), registry=MagicMock(),
                          setup_engine=MagicMock(), project_store=MagicMock())
    manifest = MagicMock()
    manifest.runtime.transport = "sdk"
    manifest.runtime.permission_modes = {"modes": [{"id": "plan", "name": "Plan"}],
                                         "unattended": "plan"}
    transport = mgr._resolve_transport(manifest, {"args": []}, permission_mode="plan")
    assert isinstance(transport, SDKTransport)
    assert transport._mode_pick == "plan"
    assert transport._mode_spec.unattended == "plan"


# ---------------------------------------------------------------------------
# Test 3 — management agent still respects the project's autonomy
# ---------------------------------------------------------------------------

def _config_for(project: dict):
    """Build an AgentConfig through the canonical builder — the single site
    every start path (chat, queue, trigger, /agents/start) now derives from."""
    from agent_os.daemon_v2.agent_manager import AgentManager

    project_store = MagicMock()
    project_store.get_project = MagicMock(return_value=project)
    settings_store = MagicMock()
    settings_store.get = MagicMock(return_value=None)
    credential_store = MagicMock()
    credential_store.get_api_key = MagicMock(return_value=None)
    mgr = AgentManager(
        project_store=project_store, ws_manager=MagicMock(),
        sub_agent_manager=MagicMock(), activity_translator=MagicMock(),
        process_manager=MagicMock(), settings_store=settings_store,
        credential_store=credential_store,
    )
    return mgr._build_agent_config_from_project(project["project_id"])


def test_management_agent_resolution_path_reads_project_autonomy():
    """The management agent still derives Autonomy from project.autonomy —
    only the sub-agent path was elevated to hardcoded HANDS_OFF.

    Behavioral, not a source grep: this used to assert that the literal
    ``autonomy_str = project.get("autonomy", "hands_off")`` appeared in
    agents_v2.py, which broke the moment that route stopped re-deriving
    config and started calling the canonical builder like every other start
    path. The invariant was never about where the line lives.
    """
    cfg = _config_for({"project_id": "p", "workspace": "/tmp/p",
                       "autonomy": "check_in"})
    assert cfg.autonomy is Autonomy.CHECK_IN


def test_management_agent_autonomy_defaults_and_survives_garbage():
    cfg = _config_for({"project_id": "p", "workspace": "/tmp/p"})
    assert cfg.autonomy is Autonomy.HANDS_OFF

    cfg = _config_for({"project_id": "p", "workspace": "/tmp/p",
                       "autonomy": "not-a-real-preset"})
    assert cfg.autonomy is Autonomy.HANDS_OFF


# ---------------------------------------------------------------------------
# Test 4 — existing CHECK_IN / SUPERVISED projects are not migrated
# ---------------------------------------------------------------------------

def test_no_runtime_migration_overwrites_existing_autonomy():
    """No code path silently rewrites an existing project's autonomy field."""
    # The scratch-create path is gated on find_scratch_project() returning None —
    # if a project (scratch or otherwise) already exists, no create is issued
    # and therefore no autonomy assignment touches its stored value.
    project_store = MagicMock()
    project_store.find_scratch_project.return_value = {
        "project_id": "proj_scratch",
        "name": "Quick Tasks",
        "autonomy": "check_in",  # legacy default from before this change
        "is_scratch": True,
    }
    settings_store = MagicMock()
    settings_store.get.return_value = MagicMock(scratch_workspace="/tmp/scratch")

    app_module._ensure_scratch_project(project_store, settings_store, "/tmp/scratch")

    project_store.create_project.assert_not_called(), (
        "existing scratch project must NOT be recreated — that would "
        "silently overwrite a user's chosen autonomy preset"
    )


def test_default_string_present_in_runtime_resolution_paths():
    """Runtime resolution paths default missing-autonomy projects to hands_off.

    Belt-and-suspenders for test 1: a legacy project written before the
    `autonomy` field existed should resolve to HANDS_OFF on next load,
    not CHECK_IN. This catches any new code path that introduces a
    `project.get("autonomy", "check_in")` fallback.
    """
    src_files = [
        Path(__file__).resolve().parents[2] / "agent_os" / "api" / "routes" / "agents_v2.py",
        Path(__file__).resolve().parents[2] / "agent_os" / "daemon_v2" / "sub_agent_manager.py",
        Path(__file__).resolve().parents[2] / "agent_os" / "api" / "app.py",
    ]
    for p in src_files:
        text = p.read_text(encoding="utf-8")
        assert 'project.get("autonomy", "check_in")' not in text, (
            f"{p.name} has a stale `project.get('autonomy', 'check_in')` "
            f"default — should be 'hands_off' (or removed entirely for "
            f"sub_agent_manager.py)"
        )
