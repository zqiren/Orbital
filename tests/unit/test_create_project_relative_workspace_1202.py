# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A project's workspace must be an absolute path.

``"."`` passed the old ``os.path.isdir`` check and resolved against the
daemon's own working directory, so the project's files became whatever
folder the daemon was started in (found 2026-12-01: the context page listed
the app's own source tree).
"""

import asyncio

import pytest
from fastapi import HTTPException

from agent_os.api.routes import agents_v2


@pytest.mark.parametrize("workspace", [".", "..", "some/relative/dir", ""])
def test_a_relative_workspace_is_refused(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "some" / "relative" / "dir").mkdir(parents=True)

    async def _never(*a, **k):  # pragma: no cover - must not be reached
        raise AssertionError("a relative workspace reached project creation")

    monkeypatch.setattr(agents_v2, "create_project_from_request", _never)
    req = agents_v2.CreateProjectRequest(name="x", workspace=workspace)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(agents_v2.create_project(req))
    assert exc.value.status_code == 400


def test_an_absolute_workspace_still_goes_through(tmp_path, monkeypatch):
    seen = []

    async def _create(req, **k):
        seen.append(req.workspace)
        return {"ok": True}

    monkeypatch.setattr(agents_v2, "create_project_from_request", _create)
    req = agents_v2.CreateProjectRequest(name="x", workspace=str(tmp_path))
    assert asyncio.run(agents_v2.create_project(req)) == {"ok": True}
    assert seen == [str(tmp_path)]
