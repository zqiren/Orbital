# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""2026-12-24: a project in iCloud Drive or another cloud drive is a project
like any other. Which folders are the drives themselves, what is offered when
macOS keeps Orbital out of one, and what the import says then."""

from __future__ import annotations

import os
import stat as st
import sys

import pytest

from agent_os.api.routes import onboarding as routes
from agent_os.onboarding import history_paths
from agent_os.onboarding.history import HistoryScanner, clear_git_cache
from agent_os.onboarding.history_paths import HistoryEnv
from agent_os.onboarding.import_scanner import scan_folder
from agent_os.onboarding.sources import claude_code
from agent_os.utils import cloud_drives
from tests.unit.test_native_projects_1223 import (  # noqa: F401  (fixtures)
    _dir, _named, _rows, api, claude_sessions, codex_db, cowork, home,
)

ICLOUD = "Library/Mobile Documents/com~apple~CloudDocs"
CLOUD = "Library/CloudStorage"

PROJECTS = [
    f"{ICLOUD}/thesis", f"{ICLOUD}/Documents/tax", f"{ICLOUD}/Work/client/site",
    "Library/Mobile Documents/iCloud~md~obsidian/Documents/Notes",
    f"{CLOUD}/Dropbox-Personal/deck", f"{CLOUD}/Dropbox/deck",
    f"{CLOUD}/OneDrive-Contoso/Documents/plan", f"{CLOUD}/Box-Box/plan",
    f"{CLOUD}/GoogleDrive-me@x.com/My Drive/book", f"{CLOUD}/GoogleDrive-me@x.com/共享云端硬盘/Team",
    # Drives kept in the home folder (older installs, Windows).
    "Dropbox/deck", "Dropbox (Personal)/deck", "OneDrive/book", "OneDrive - Contoso/Documents/plan",
    "Google Drive/book", "iCloudDrive/thesis",
    # Not a drive, only named a bit like one.
    "Dropbox-clone", "OneDriveSync", "code/OneDrive",
]
DRIVES = [
    "Library/Mobile Documents", ICLOUD, "Library/Mobile Documents/iCloud~md~obsidian",
    "Library/Mobile Documents/iCloud~md~obsidian/Documents",
    f"{ICLOUD}/Desktop", f"{ICLOUD}/Documents", f"{ICLOUD}/Downloads",
    CLOUD, f"{CLOUD}/Dropbox-Personal", f"{CLOUD}/OneDrive-Contoso",
    f"{CLOUD}/OneDrive-Contoso/Documents", f"{CLOUD}/GoogleDrive-me@x.com",
    f"{CLOUD}/GoogleDrive-me@x.com/My Drive", f"{CLOUD}/GoogleDrive-me@x.com/共享云端硬盘",
    "Dropbox", "Dropbox (Personal)", "OneDrive", "OneDrive - Contoso", "OneDrive - Contoso/Desktop",
    "Google Drive", "iCloudDrive",
]
STILL_TEMP = [
    "Library", "Library/x", "Library/Application Support/Claude/work", "Library/Caches/p",
    "Library/Mobile Documents-old/p", "Library/CloudStorageX/p", "AppData/Local/Temp/a",
]


@pytest.mark.parametrize("rel", PROJECTS)
def test_a_folder_in_a_cloud_drive_is_a_project_folder(home, rel):
    env = HistoryEnv.for_home(str(home))
    path = os.path.join(str(home), *rel.split("/"))
    assert (env.is_temp(path), env.is_container(path)) == (False, False)


@pytest.mark.parametrize("rel", DRIVES)
def test_the_drives_themselves_are_containers(home, rel):
    env = HistoryEnv.for_home(str(home))
    path = os.path.join(str(home), *rel.split("/"))
    assert (env.is_temp(path), env.is_container(path)) == (False, True)


@pytest.mark.parametrize("rel", STILL_TEMP)
def test_the_rest_of_library_stays_out(home, rel):
    assert HistoryEnv.for_home(str(home)).is_temp(os.path.join(str(home), *rel.split("/")))


def test_a_temp_root_that_holds_the_home_still_wins(home):
    """Only ~/Library is lifted for the drives, no other temp root."""
    env = HistoryEnv.for_home(str(home), temp_roots=(str(home),))
    assert env.is_temp(str(home / ICLOUD / "thesis"))


# ---------------------------------------------------------------------------
# Everywhere the scan is used
# ---------------------------------------------------------------------------


def test_native_projects_in_cloud_drives_are_offered(home):
    codex_db(home, [("论文", [_dir(home, f"{ICLOUD}/thesis")]), ("drive", [_dir(home, ICLOUD)]),
                    ("cache", [_dir(home, "Library/Caches/p")]), ("home drive", [_dir(home, "OneDrive")]),
                    ("Book", [_dir(home, "OneDrive/book")])])
    cowork(home, [("Deck", [_dir(home, f"{CLOUD}/Dropbox-Personal/deck")])])
    assert _named(home) == [("论文", f"{ICLOUD}/thesis"), ("Book", "OneDrive/book"),
                            ("Deck", f"{CLOUD}/Dropbox-Personal/deck")]
    assert all(r["preticked"] for r in _rows(home))


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks")
def test_the_home_link_to_a_drive_and_its_real_place_are_one_project(home):
    """Dropbox leaves ~/Dropbox as a link to ~/Library/CloudStorage/Dropbox."""
    real = _dir(home, f"{CLOUD}/Dropbox/deck")
    os.symlink(home / CLOUD / "Dropbox", home / "Dropbox", target_is_directory=True)
    codex_db(home, [("Deck", [str(home / "Dropbox/deck")])])
    claude_sessions(home, real, 3)
    (row,) = _rows(home)
    assert (row["name"], row["session_count"], row["preticked"]) == ("Deck", 3, True)


def test_conversation_folders_in_cloud_drives_are_offered(home):
    keep = [_dir(home, f"{ICLOUD}/thesis"), _dir(home, f"{CLOUD}/OneDrive-X/plan"), _dir(home, "Dropbox/deck")]
    for p in [*keep, _dir(home, ICLOUD), _dir(home, "Library/Caches/p")]:
        claude_sessions(home, p, 3)
    assert {r["path"] for r in _rows(home)} == set(keep)
    scanner = HistoryScanner(None, home=str(home), sources=[claude_code.SOURCE],
                             env=HistoryEnv.for_home(str(home)))
    scanner.start()
    assert scanner.wait(10)
    assert set(scanner.analysis().projects) == set(keep)


def test_add_folder_on_a_drive_lists_its_folders(home):
    for n in ("thesis", "book", "Documents/tax"):
        _dir(home, f"{ICLOUD}/{n}")
    env = HistoryEnv.for_home(str(home))
    res = scan_folder(str(home / ICLOUD), env=env)
    assert (res.single, [r.name for r in res.rows]) == (False, ["book", "thesis"])
    res = scan_folder(str(home / ICLOUD / "Documents"), env=env)
    assert (res.single, [r.name for r in res.rows]) == (False, ["tax"])
    # An empty drive is not a project.
    assert scan_folder(_dir(home, f"{CLOUD}/Box-Box"), env=env).rows == []


def test_the_scan_never_lists_a_cloud_project(home, monkeypatch):
    """Cloud files download on read: the scan looks at the folder's own
    AGENTS.md / CLAUDE.md / .git and lists nothing in it."""
    p = _dir(home, f"{ICLOUD}/thesis")
    codex_db(home, [("t", [p])])
    claude_sessions(home, p, 3)
    listed = []
    for name in ("scandir", "listdir"):
        real = getattr(os, name)
        monkeypatch.setattr(os, name, lambda path=".", _r=real: (listed.append(str(path)), _r(path))[1])
    _rows(home)
    assert not [x for x in listed if x.startswith(str(home / "Library/Mobile Documents"))]


# ---------------------------------------------------------------------------
# macOS keeps Orbital out of the drive
# ---------------------------------------------------------------------------


@pytest.fixture
def denied(monkeypatch):
    """Folders the daemon cannot check: ``stat`` itself is refused."""
    paths: set[str] = set()
    real = os.stat

    def stat(path, *a, **kw):
        if isinstance(path, (str, os.PathLike)) and any(
                str(path) == d or str(path).startswith(d + os.sep) for d in paths):
            raise PermissionError(1, "Operation not permitted", str(path))
        return real(path, *a, **kw)
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(os.path, "isdir", lambda p: _quiet(lambda: st.S_ISDIR(stat(p).st_mode)))
    return paths


def _quiet(fn):
    try:
        return fn()
    except (OSError, ValueError):
        return False


def test_folder_state_tells_denied_from_missing(home, denied):
    d = _dir(home, f"{ICLOUD}/thesis")
    f = home / "file"
    f.write_text("x")
    assert history_paths.folder_state(d) == "folder"
    assert history_paths.folder_state(str(home / "gone")) == "missing"
    assert history_paths.folder_state(str(f)) == "missing"
    denied.add(d)
    assert history_paths.folder_state(d) == "denied"


def test_a_native_project_that_cannot_be_checked_is_offered_a_missing_one_is_not(home, denied):
    d = _dir(home, f"{ICLOUD}/thesis")
    codex_db(home, [("论文", [d]), ("gone", [str(home / ICLOUD / "gone")])])
    denied.add(d)
    (row,) = _rows(home)
    assert (row["name"], row["path"], row["preticked"]) == ("论文", d, True)


def test_a_conversation_folder_that_cannot_be_checked_is_not_offered(home, denied):
    d = _dir(home, f"{ICLOUD}/thesis")
    claude_sessions(home, d, 5)
    denied.add(d)
    clear_git_cache()
    assert _rows(home) == []


@pytest.mark.parametrize("how", ["stat", "list"])
def test_importing_a_folder_macos_keeps_closed_says_denied(home, api, denied, monkeypatch, how):
    """``list`` is what macOS really does for iCloud Drive: ``stat`` answers,
    reading the folder is refused."""
    d, ok = _dir(home, f"{ICLOUD}/thesis"), _dir(home, f"{CLOUD}/Dropbox-Personal/deck")
    codex_db(home, [("论文", [d]), ("Deck", [ok])])
    if how == "stat":
        denied.add(d)
    else:
        real = os.scandir

        def scandir(path="."):
            if str(path) == d:
                raise PermissionError(1, "Operation not permitted", d)
            return real(path)
        monkeypatch.setattr(os, "scandir", scandir)
    body = {"folders": [d, ok, str(home / "gone")]}
    out = api.client.post("/api/v2/onboarding/import", json=body).json()
    assert [c["name"] for c in out["created"]] == ["Deck"]
    # Only macOS names itself: its refusal is lifted in System Settings.
    by = {"blocked_by": "macos"} if sys.platform == "darwin" else {}
    assert out["skipped"] == [{"path": d, "reason": "denied", **by}, {"path": str(home / "gone"), "reason": "missing"}]
    # Allowed since: the same request (the notice's Try again) brings it in.
    denied.clear()
    if how == "list":
        monkeypatch.setattr(os, "scandir", real)
    out = api.client.post("/api/v2/onboarding/import", json=body).json()
    assert [c["name"] for c in out["created"]] == ["论文"]


def test_the_install_command_names_a_folder_it_may_not_read(home, denied):
    d = _dir(home, f"{ICLOUD}/thesis")
    assert routes._refused_folder(d) is None
    denied.add(d)
    assert routes._refused_folder(d) == "Orbital is not allowed to read it"
    assert routes._refused_folder(str(home / "gone")) == "no such folder"


# ---------------------------------------------------------------------------
# The folder picker's shortcuts
# ---------------------------------------------------------------------------


def test_the_drives_on_this_computer_are_named_as_the_system_names_them(home):
    assert cloud_drives.library_drives(str(home)) == []
    for rel in (ICLOUD, f"{CLOUD}/OneDrive-Contoso", f"{CLOUD}/Dropbox-Personal", f"{CLOUD}/.tmp"):
        _dir(home, rel)
    (home / CLOUD / ".DS_Store").write_text("")
    assert cloud_drives.library_drives(str(home)) == [
        ("iCloud Drive", str(home / ICLOUD)),
        ("Dropbox-Personal", str(home / CLOUD / "Dropbox-Personal")),
        ("OneDrive-Contoso", str(home / CLOUD / "OneDrive-Contoso"))]


def test_the_mac_picker_offers_them_first_after_the_usual_folders(home, monkeypatch):
    from pathlib import Path

    from agent_os.platform.macos.provider import MacOSPlatformProvider
    _dir(home, ICLOUD)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    got = MacOSPlatformProvider().get_available_folders()
    assert [f.display_name for f in got][:4] == ["Desktop", "Documents", "Downloads", "iCloud Drive"]
    assert got[3].path == str(home / ICLOUD) and got[3].accessible is True


def test_the_install_command_says_which_projects_it_could_not_bring_in():
    from agent_os.onboarding.agent_setup import import_text
    kw = dict(workspace="/u/app", already=0, unknown=[], answering=None, answering_name=None,
              asked_agent=None, pinned=False, manager_ready=True, home="/u")
    text = import_text(created=2, closed=["/u/Library/CloudStorage/Dropbox/deck"], **kw).replace(os.sep, "/")
    assert "Brought 2 projects" in text
    assert "does not let Orbital read it: ~/Library/CloudStorage/Dropbox/deck" in text
    assert "already in Orbital" not in import_text(created=0, closed=["/u/x"], **kw)
    assert "Not brought in" not in import_text(created=0, **kw)
