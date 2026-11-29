# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The project page is a copy: web/src/vendor/project-page/ is written only by
scripts/sync_project_page.py from the Orbit plugin repo (its home,
web/src/project-page/). Editing the copy fails here; edit the plugin's
folder and sync again."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COPY = os.path.join(ROOT, "web", "src", "vendor", "project-page")


def _manifest() -> dict:
    with open(os.path.join(COPY, "MANIFEST.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _files() -> set[str]:
    out = set()
    for dirpath, dirnames, filenames in os.walk(COPY):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for name in filenames:
            if name in {"MANIFEST.json", ".DS_Store"} or name.endswith(".pyc"):
                continue
            out.add(os.path.relpath(os.path.join(dirpath, name), COPY).replace(os.sep, "/"))
    return out


def test_every_copied_file_matches_its_manifest_hash():
    m = _manifest()
    assert re.fullmatch(r"[0-9a-f]{40}", m["commit"]), "the plugin commit the copy was taken from"
    assert m["files"], "the manifest lists the copied files"
    for entry in m["files"]:
        with open(os.path.join(COPY, *entry["path"].split("/")), "rb") as fh:
            data = fh.read()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], (
            f"{entry['path']} was edited in the app's copy: edit web/src/project-page/ in the Orbit plugin repo, "
            "then run scripts/sync_project_page.py")


def test_git_checks_the_copy_out_byte_for_byte():
    """The hashes are of the bytes the sync wrote. A Windows checkout
    (core.autocrlf=true) would write CRLF and fail the hash test above with no
    edit at all, so .gitattributes marks the folder -text: no line-ending
    conversion on checkout or add, on any platform."""
    if shutil.which("git") is None or not os.path.exists(os.path.join(ROOT, ".git")):
        pytest.skip("not a git checkout")
    folder = ("web", "src", "vendor", "project-page")
    paths = ["/".join((*folder, e["path"])) for e in _manifest()["files"]] + ["/".join((*folder, "MANIFEST.json"))]
    out = subprocess.run(["git", "check-attr", "text", "--", *paths], cwd=ROOT, capture_output=True, text=True, check=True)
    converted = [line for line in out.stdout.splitlines() if not line.endswith(": text: unset")]
    assert len(out.stdout.splitlines()) == len(paths)
    assert not converted, f"git may convert line endings in the copy (.gitattributes needs -text there): {converted[:3]}"


def test_nothing_in_the_copy_is_unaccounted_for():
    assert _files() == {e["path"] for e in _manifest()["files"]}


def test_the_copy_says_where_to_edit():
    with open(os.path.join(COPY, "README.md"), encoding="utf-8") as fh:
        head = fh.read(600)
    assert "edit it in the Orbit plugin repo" in head and "Never edit the copy" in head


def test_the_app_imports_the_page_only_through_its_alias():
    """No app file reaches into the copy by a relative path, so the dev alias (dev/projectPage.ts) can point the whole
    page at a plugin checkout; and nothing in the copy imports from the app."""
    web = os.path.join(ROOT, "web", "src")
    for dirpath, _dirs, filenames in os.walk(web):
        if dirpath.startswith(COPY):
            continue
        for name in filenames:
            if name.endswith((".ts", ".tsx")):
                with open(os.path.join(dirpath, name), encoding="utf-8") as fh:
                    text = fh.read()
                assert not re.search(r"from '[./]+/vendor/project-page", text), name
    for rel in _files():
        if rel.endswith((".ts", ".tsx")):
            with open(os.path.join(COPY, *rel.split("/")), encoding="utf-8") as fh:
                for spec in re.findall(r"from '([^']+)'", fh.read()):
                    assert spec.startswith("./") or spec.startswith("../") or spec == "react", (rel, spec)
                    assert not spec.startswith("../../"), (rel, spec)
