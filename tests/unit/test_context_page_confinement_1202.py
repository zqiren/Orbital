# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The project context page stays inside the project's folder (batch 1201
verification, defects D1 and D2):

* the folder walk does not go through a Windows junction (a directory link
  that needs no privilege, and that ``is_dir(follow_symlinks=False)`` calls a
  plain directory) any more than through a symlink: not out of the folder,
  and not round and round a link back into it;
* a file-history row whose path leaves the folder (``..``, an absolute path,
  a drive-relative one, in either separator) is no artifact, and nothing
  asks the disk whether it exists.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from agent_os.context_page import artifacts as art
from agent_os.context_page import memory
from agent_os.context_page import page

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows thing")


def _write(path, text="x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _junction(link: str, target: str) -> None:
    r = subprocess.run(["cmd", "/c", "mklink", "/J", link, target], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"mklink /J failed: {(r.stdout or r.stderr).strip()}")


def _symlink(target: str, link: str) -> None:
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"symlinks unavailable here: {e}")


@pytest.fixture
def folders(tmp_path):
    ws, outside = str(tmp_path / "ws"), str(tmp_path / "outside")
    _write(os.path.join(ws, "docs", "plan.md"))
    _write(os.path.join(ws, "site", "index.html"))
    _write(os.path.join(outside, "leak.md"), "# not the project's")
    return ws, outside


# -- the walk ------------------------------------------------------------------


@windows_only
def test_a_junction_out_of_the_folder_is_not_walked(folders):
    ws, outside = folders
    _junction(os.path.join(ws, "jx"), outside)
    _junction(os.path.join(ws, "docs", "deep"), outside)
    assert set(art.found_files(ws)) == {"docs/plan.md", "site/index.html"}


@windows_only
def test_a_junction_back_into_the_folder_does_not_multiply_the_listing(folders):
    ws, _outside = folders
    _junction(os.path.join(ws, "loop"), ws)
    _junction(os.path.join(ws, "docs", "up"), ws)
    assert set(art.found_files(ws)) == {"docs/plan.md", "site/index.html"}


@windows_only
def test_a_junction_made_after_the_first_walk_is_not_walked_either(folders):
    """The walk caches each folder by its modification time: a link added
    later is seen (the folder changed) and still skipped."""
    ws, outside = folders
    assert set(art.found_files(ws)) == {"docs/plan.md", "site/index.html"}
    _junction(os.path.join(ws, "jx"), outside)
    assert set(art.found_files(ws)) == {"docs/plan.md", "site/index.html"}


def test_a_symlink_out_of_the_folder_is_not_walked(folders):
    ws, outside = folders
    _symlink(outside, os.path.join(ws, "lx"))
    assert set(art.found_files(ws)) == {"docs/plan.md", "site/index.html"}


def test_a_symlink_back_into_the_folder_does_not_multiply_the_listing(folders):
    ws, _outside = folders
    _symlink(ws, os.path.join(ws, "loop"))
    assert set(art.found_files(ws)) == {"docs/plan.md", "site/index.html"}


def test_a_plain_folder_is_still_walked(folders):
    ws, _outside = folders
    _write(os.path.join(ws, "a", "b", "c", "deep.pdf"))
    assert "a/b/c/deep.pdf" in art.found_files(ws)


# -- the history's paths -----------------------------------------------------------

ESCAPES = [
    "../x.md", "..\\x.md", "docs/../../x.md", "docs\\..\\..\\x.md", "..", "../",
    "/etc/x.md", "\\x.md", "\\\\server\\share\\x.md", "//server/share/x.md",
    "C:/Windows/x.md", "C:\\Windows\\x.md", "c:x.md", "C:..\\x.md", "\\\\?\\C:\\x.md",
    "docs/C:/x.md", "docs/\x00.md",
]


@pytest.mark.parametrize("rel", ESCAPES)
def test_confined_refuses_a_path_that_leaves_the_folder(rel):
    assert art.confined(rel) is None


@pytest.mark.parametrize("rel,want", [
    ("docs/a.md", "docs/a.md"), ("docs\\a.md", "docs/a.md"), ("./docs/./a.md", "docs/a.md"),
    ("docs//a.md", "docs/a.md"), ("a.md", "a.md"), ("docs/..a.md", "docs/..a.md"),
    ("中文/报告.md", "中文/报告.md"), ("a b/c d.html", "a b/c d.html"),
])
def test_confined_keeps_a_path_inside_the_folder(rel, want):
    assert art.confined(rel) == want


@pytest.mark.parametrize("rel", ["", ".", "./", None, 5])
def test_confined_refuses_what_is_no_file_path(rel):
    assert art.confined(rel) is None


def _row(path, sid="s1"):
    return {"v": 1, "ts": "2026-11-26T10:00:00+00:00", "path": path, "sha": "x", "kind": "create",
            "attrib": {"kind": "tool", "sessions": [{"session_id": sid, "agents": ["orbital"]}]}}


def _history(ws, rows):
    path = art.versions_path(ws)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(r) for r in rows) + "\n")


def test_history_rows_that_leave_the_folder_are_not_read(folders):
    ws, _outside = folders
    _write(os.path.join(os.path.dirname(ws), "x.md"), "# beside the project, not in it")
    _history(ws, [_row(p) for p in ESCAPES] + [_row("docs\\plan.md"), _row("./site/index.html")])
    assert sorted(v["path"] for v in art.read_versions(ws)) == ["docs/plan.md", "site/index.html"]


def _empty_memory(ws):
    return {"exists": False, "loads": 0, "files": [memory.read_file(ws, k) for k in memory.FILES]}


def _entry(sid):
    return {"session_id": sid, "session_uuid": sid, "last_activity_at": "2026-11-26T10:00:00+00:00",
            "pinned_target": None, "trigger_type": None, "origin": None, "name": sid}


def test_the_page_lists_no_file_outside_the_folder_and_does_not_probe_for_it(folders, monkeypatch):
    """``build`` is handed the rows as they are (not only through
    ``read_versions``): it confines them itself, before ``exists``."""
    ws, _outside = folders
    _write(os.path.join(os.path.dirname(ws), "x.md"), "# beside the project, not in it")
    probed: list[str] = []
    real_isfile = os.path.isfile

    def isfile(p):
        probed.append(os.path.normpath(os.fspath(p)))
        return real_isfile(p)

    monkeypatch.setattr(page.os.path, "isfile", isfile)
    versions = [{"path": p, "ts": "2026-11-26T10:00:00+00:00", "kind": "create",
                 "sessions": [{"session_id": "s1", "agents": ["orbital"]}], "user": False, "orbital": False}
                for p in ESCAPES + ["docs/plan.md"]]
    out = page.build(workspace=ws, entries=[_entry("s1")], ledger={}, native={}, native_paths={}, native_written={},
                     versions=versions, mem=_empty_memory(ws), unfinished={}, today="2026-11-29")
    assert [a["rel"] for a in out["artifacts"]] == ["docs/plan.md"]
    assert out["sessions"][0]["artifacts"] == 1
    assert out["by_agent"]["orbital"]["artifacts"] == 1
    root = os.path.normpath(ws) + os.sep
    assert probed and all(p.startswith(root) for p in probed), probed


def test_an_imported_session_s_edit_outside_the_folder_is_not_listed(folders):
    ws, _outside = folders
    e = {**_entry("imp_codex_1"), "imported": {"agent": "codex", "native_id": "n1"}}
    out = page.build(workspace=ws, entries=[e], ledger={}, native={}, native_paths={},
                     native_written={"imp_codex_1": {"../x.md": (2, True), "docs/plan.md": (1, False)}},
                     versions=[], mem=_empty_memory(ws), unfinished={}, today="2026-11-29")
    assert [a["rel"] for a in out["artifacts"]] == ["docs/plan.md"]


def test_project_context_from_disk_with_hostile_history(folders):
    ws, _outside = folders
    _write(os.path.join(os.path.dirname(ws), "x.md"))
    _history(ws, [_row("../x.md"), _row("C:/Windows/win.ini.md"), _row("docs/plan.md")])
    out = page.project_context({"project_id": "p1", "name": "P", "workspace": ws}, [_entry("s1")])
    rels = [a["rel"] for a in out["artifacts"]]
    assert sorted(rels) == ["docs/plan.md", "site/index.html"]
