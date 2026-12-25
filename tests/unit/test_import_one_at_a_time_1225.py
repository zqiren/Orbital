# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""An import held by a macOS permission prompt, and one macOS refused
(real iCloud Drive test, 2026-12-25: the same folder came in as ``sub-a``
and ``sub-a-2``)."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from agent_os.api.routes import agents_v2
from agent_os.api.routes import onboarding as routes


@pytest.fixture
def world(monkeypatch):
    made = []

    async def create(folder, members, sort_key=None, name=None):
        made.append(folder)
        return {"project_id": f"p{len(made)}", "name": folder, "workspace": folder}

    monkeypatch.setattr(routes, "_project_store", object())
    monkeypatch.setattr(routes, "get_scanner", lambda: SimpleNamespace(
        start=lambda: None, wait=lambda s: None, analysis=lambda: None))
    monkeypatch.setattr(routes, "native_names", dict)
    monkeypatch.setattr(routes, "_existing_workspaces", lambda: list(made))
    monkeypatch.setattr(routes, "_create_imported", create)
    monkeypatch.setattr(agents_v2, "top_sort_position", lambda: 0)
    monkeypatch.setattr(routes, "_import_lock", asyncio.Lock())
    return made


async def test_a_second_import_during_the_prompt_creates_nothing_twice(world, monkeypatch, tmp_path):
    answered = threading.Event()
    monkeypatch.setattr(routes, "_not_importable", lambda path: answered.wait(10) and None)
    body = routes.ImportBody(folders=[str(tmp_path)])
    first = asyncio.create_task(routes.import_projects(body))
    second = asyncio.create_task(routes.import_projects(body))
    await asyncio.sleep(0.1)
    answered.set()
    a, b = await asyncio.gather(first, second)
    assert world == [str(tmp_path)]
    assert len(a["created"]) == 1 and b["created"] == []
    assert b["skipped"][0]["reason"] == "already_imported"


@pytest.mark.parametrize("platform, blocked_by", [("darwin", "macos"), ("win32", None)])
async def test_a_refused_folder_says_who_refused_it(world, monkeypatch, tmp_path, platform, blocked_by):
    monkeypatch.setattr(routes, "_not_importable", lambda path: "denied")
    monkeypatch.setattr(routes, "sys", SimpleNamespace(platform=platform), raising=False)
    result = await routes.import_projects(routes.ImportBody(folders=[str(tmp_path)]))
    assert result["skipped"][0]["reason"] == "denied"
    assert result["skipped"][0].get("blocked_by") == blocked_by
