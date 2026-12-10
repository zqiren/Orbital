# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fresh-install rig: dsh on OpenCode Go must not send DeepSeek-only fields.

dsh 0.2.2 adds ``dsh_session_log`` and ``dsh_plugin_packages`` to every
Messages request body. Between 2026-12-08 and 2026-12-10 OpenCode Go began
answering any unknown body field on a non-Anthropic model with 400
"<field>: requires a native Anthropic Messages target", which failed the
fresh-install step 5d-dispatch for dsh on macOS and Windows. The rig turns
both plugins off in dsh's home-level layer (``$DSH_HOME/cordis.patch.yml``),
which dsh applies to every profile, including the ``acp`` one Orbital boots.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
RIG = REPO / "tests" / "fresh_install" / "rig" / "configure-workers.mjs"
SCENARIO = REPO / "tests" / "fresh_install" / "scenario.mjs"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _configure_uploads(dsh_home: Path) -> subprocess.CompletedProcess:
    script = (
        f"import({json.dumps(RIG.as_uri())})"
        ".then((m) => { m.configureDshUploads(); })"
        ".catch((e) => { console.error(e.message); process.exit(3); });"
    )
    env = {**os.environ, "DSH_HOME": str(dsh_home)}
    return subprocess.run(["node", "-e", script], env=env, capture_output=True,
                          text=True, timeout=60)


def test_rig_turns_off_both_deepseek_only_request_fields(tmp_path):
    dsh_home = tmp_path / ".dsh"
    result = _configure_uploads(dsh_home)
    assert result.returncode == 0, result.stderr

    rows = yaml.safe_load((dsh_home / "cordis.patch.yml").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in rows}
    # Home-level layer, not profiles/desktop: Orbital boots the `acp` profile
    # and mirrors only provider rows from the desktop one.
    for plugin in ("session-log-deepseek", "plugin-package-inventory-deepseek"):
        assert by_id[plugin]["config"] == {"enabled": False}


def test_rig_never_overwrites_a_real_dsh_home_layer(tmp_path):
    dsh_home = tmp_path / ".dsh"
    dsh_home.mkdir()
    real = dsh_home / "cordis.patch.yml"
    real.write_text("- id: something-the-user-set\n", encoding="utf-8")

    result = _configure_uploads(dsh_home)

    assert result.returncode == 3
    assert real.read_text(encoding="utf-8") == "- id: something-the-user-set\n"


def test_scenario_applies_it_whenever_dsh_is_the_acp_agent():
    source = SCENARIO.read_text(encoding="utf-8")
    assert "if (opts.acp === 'dsh') configureDshUploads(" in source
