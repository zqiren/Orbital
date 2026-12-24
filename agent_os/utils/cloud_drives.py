# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Where cloud drives live on this computer (2026-12-24).

macOS keeps them under ``~/Library``: iCloud Drive in ``Mobile Documents``
(``com~apple~CloudDocs`` is the drive itself, every other entry is one app's
own folder), and Dropbox, Google Drive, OneDrive, Box and the others in
``CloudStorage/<Provider>-<account>``. Older installs, and Windows, keep them
in the home folder. A project in a drive is a project like any other; the
drive, like the home folder, is the folder of everything and never one
project. Pure path rules, except :func:`library_drives`."""

from __future__ import annotations

import os
import re

_ICLOUD = "com~apple~clouddocs"
# The user's Desktop and Documents, kept in a drive (iCloud's "Desktop &
# Documents", OneDrive's backup).
_USER_FOLDERS = frozenset({"desktop", "documents", "downloads"})
# "Dropbox (Personal)", "OneDrive - Contoso", "OneDrive-Personal".
_HOME_DRIVE = re.compile(
    r"dropbox( \(.+\))?|onedrive( ?- ?.+)?|google ?drive|icloud ?drive", re.IGNORECASE)


def library_roots(home: str) -> tuple[str, str]:
    """The two folders of ``~/Library`` that hold cloud drives."""
    library = os.path.join(home, "Library")
    return os.path.join(library, "Mobile Documents"), os.path.join(library, "CloudStorage")


def is_drive_root(rel: str) -> bool:
    """``rel``, a path relative to the home folder, is a drive or a folder
    that holds drives, not a folder the user keeps in one."""
    parts = [p for p in os.path.normpath(rel).split(os.sep) if p not in ("", ".")]
    if len(parts) >= 2 and parts[0].lower() == "library":
        kind, inside = parts[1].lower(), parts[2:]
        if kind == "mobile documents":
            if len(inside) < 2:
                return True
            # An app's own folder keeps the user's files in Documents.
            names = _USER_FOLDERS if inside[0].lower() == _ICLOUD else {"documents"}
            return len(inside) == 2 and inside[1].lower() in names
        if kind != "cloudstorage":
            return False
        if len(inside) < 2:
            return True
        # Google Drive's account folder holds "My Drive" and "Shared drives",
        # named in the user's language.
        return len(inside) == 2 and (inside[0].lower().startswith("googledrive")
                                     or inside[1].lower() in _USER_FOLDERS)
    if not parts or not _HOME_DRIVE.fullmatch(parts[0]):
        return False
    return len(parts) == 1 or (len(parts) == 2 and parts[1].lower() in _USER_FOLDERS)


def library_drives(home: str) -> list[tuple[str, str]]:
    """``(name, path)`` of the drives under ``~/Library``, which a file
    browser does not lead to: iCloud Drive, then the others under the name
    their folder has. The drives themselves are not read."""
    mobile, storage = library_roots(home)
    icloud = os.path.join(mobile, "com~apple~CloudDocs")
    out = [("iCloud Drive", icloud)] if os.path.isdir(icloud) else []
    try:
        names = sorted(os.listdir(storage), key=str.casefold)
    except OSError:
        names = []
    return out + [(n, os.path.join(storage, n)) for n in names
                  if not n.startswith(".") and os.path.isdir(os.path.join(storage, n))]
