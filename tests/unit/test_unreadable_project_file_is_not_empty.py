# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A project's goals or rules file that cannot be read is not an empty file.

``GET /projects/{id}`` answered 200 with "" for a file that exists but could
not be opened (no permission, locked by another program). Project Settings
showed an empty box, and the first edit replaced the file. Now the load fails,
which keeps the boxes disabled, and a save does not replace such a file.

The files here are write-only (mode 0200): reading fails while writing would
work, which is the case that lost the text.
"""

from __future__ import annotations

import os
import sys

import pytest
from fastapi.testclient import TestClient

from agent_os.agent.project_paths import ProjectPaths
from agent_os.utils import text_io
from tests.unit.keyless_harness import build_client, create_project

TEXT = "Ship on Fridays.\n"
FIELDS = {"project_goals_content": "project_goals",
          "user_directives_content": "user_directives"}

needs_modes = pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="file modes do not stop this user from reading")


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("AGENT_OS_API_KEY", raising=False)


@pytest.fixture
def project(tmp_path):
    """(client, project url, project store, project id, workspace paths)."""
    client, deps = build_client(tmp_path, keyed=False)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    pid = create_project(client, workspace)["project_id"]
    paths = ProjectPaths(str(workspace))
    os.makedirs(paths.instructions_dir, exist_ok=True)
    # A failing route answers 500, as it does to the page.
    return (TestClient(client.app, raise_server_exceptions=False),
            f"/api/v2/projects/{pid}", deps["project_store"], pid, paths)


def _write_only(path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(TEXT)
    os.chmod(path, 0o200)
    with pytest.raises(PermissionError):
        open(path, encoding="utf-8")


def _on_disk(path: str) -> str:
    os.chmod(path, 0o600)
    with open(path, encoding="utf-8") as f:
        return f.read()


@needs_modes
@pytest.mark.parametrize("field", FIELDS)
def test_an_unreadable_file_fails_the_load(project, field):
    client, url, _store, _pid, paths = project
    _write_only(getattr(paths, FIELDS[field]))

    resp = client.get(url)

    assert resp.status_code == 500, resp.json().get(field)


@needs_modes
@pytest.mark.parametrize("field", FIELDS)
def test_a_save_does_not_replace_an_unreadable_file(project, field):
    client, url, _store, _pid, paths = project
    path = getattr(paths, FIELDS[field])
    _write_only(path)

    resp = client.put(url, json={field: "x"})

    assert _on_disk(path) == TEXT
    assert resp.status_code == 500


@needs_modes
def test_other_settings_still_save_and_do_not_report_the_file_as_empty(project):
    client, url, store, pid, paths = project
    _write_only(paths.project_goals)

    resp = client.put(url, json={"budget_limit_usd": 5})

    assert resp.status_code == 200
    assert store.get_project(pid)["budget_limit_usd"] == 5
    assert "project_goals_content" not in resp.json()


@pytest.mark.parametrize("field", FIELDS)
def test_a_missing_file_is_empty_and_a_save_creates_it(project, field):
    client, url, _store, _pid, paths = project
    path = getattr(paths, FIELDS[field])
    if os.path.exists(path):
        os.remove(path)
    assert client.get(url).json()[field] == ""

    assert client.put(url, json={field: TEXT}).json()[field] == TEXT

    assert client.get(url).json()[field] == TEXT


@pytest.mark.parametrize("field", FIELDS)
def test_a_non_utf8_file_is_shown_the_way_agents_read_it(project, field, monkeypatch):
    monkeypatch.setattr(text_io, "_is_windows", lambda: True)
    monkeypatch.setattr(text_io, "_preferred_encoding", lambda: "cp936")
    client, url, _store, _pid, paths = project
    raw = "回答请用简体中文。\n".encode("gbk")
    path = getattr(paths, FIELDS[field])
    with open(path, "wb") as f:
        f.write(raw)

    resp = client.get(url)

    assert resp.status_code == 200
    assert resp.json()[field] == "回答请用简体中文。\n"
    with open(path, "rb") as f:
        assert f.read() == raw
