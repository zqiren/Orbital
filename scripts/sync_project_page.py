# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Copy the project page from the Orbit plugin repo into the app.

The page (the 30° tree, the orbit, the figures, the artifact sheet, their
styles, data type, model, words and tests) lives in the plugin repo at
``web/src/project-page/``; it is its home and the only place to edit it. The
app carries a byte-identical copy at ``web/src/vendor/project-page/``, written
only by this script, with ``MANIFEST.json`` beside it: the plugin repo, the
commit, whether the files were read from uncommitted changes, and a SHA-256
of every file. ``tests/unit/test_project_page_vendor.py`` fails when a copied
file differs from the manifest (someone edited the copy).

    python scripts/sync_project_page.py --from ~/Desktop/Orbital-plugin        # the files as they are in that checkout
    python scripts/sync_project_page.py --commit 71f129a [--repo <plugin repo>] # the files at a commit (git show; read only)
    python scripts/sync_project_page.py --from <checkout> --check               # compare, write nothing (exit 1 on a difference)

The same conventions as the plugin's own ``tools/sync_from_app.py`` (which
copies app code the other way): byte-identical copies, a manifest of hashes,
``--check``. Nothing in either repo's git state is changed (``git show``,
``git rev-parse`` and ``git status`` only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COPY = os.path.join(ROOT, "web", "src", "vendor", "project-page")
MANIFEST = os.path.join(COPY, "MANIFEST.json")
SOURCE = "web/src/project-page"          # in the plugin repo
DEFAULT_REPO = "~/Desktop/Orbital-plugin"
SKIP = {".DS_Store", "__pycache__", "MANIFEST.json"}


def _home(path: str) -> str:
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if path == home or path.startswith(home + os.sep) else path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(repo: str, *args: str) -> str:
    out = subprocess.run(["git", "-C", repo, *args], capture_output=True)
    if out.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed in {repo}: {out.stderr.decode(errors='replace').strip()}")
    return out.stdout.decode()


def from_tree(repo: str) -> dict[str, bytes]:
    """Every file under the plugin's folder, as it is on disk."""
    base = os.path.join(repo, *SOURCE.split("/"))
    if not os.path.isdir(base):
        sys.exit(f"no {SOURCE} in {repo}")
    files: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP)
        for name in sorted(filenames):
            if name in SKIP or name.endswith(".pyc"):
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, base).replace(os.sep, "/")
            with open(full, "rb") as fh:
                files[rel] = fh.read()
    return files


def from_commit(repo: str, commit: str) -> dict[str, bytes]:
    """Every file under the plugin's folder at ``commit``."""
    names = [n for n in _git(repo, "ls-tree", "-r", "--name-only", commit, SOURCE + "/").splitlines() if n]
    if not names:
        sys.exit(f"{SOURCE} is not in {repo} at {commit}")
    out: dict[str, bytes] = {}
    for n in names:
        rel = n[len(SOURCE) + 1:]
        if rel.split("/")[-1] in SKIP:
            continue
        data = subprocess.run(["git", "-C", repo, "show", f"{commit}:{n}"], capture_output=True)
        if data.returncode != 0:
            sys.exit(f"git show {commit}:{n} failed")
        out[rel] = data.stdout
    return out


def copied() -> dict[str, bytes]:
    """The app's copy as it is on disk (without the manifest)."""
    files: dict[str, bytes] = {}
    if not os.path.isdir(COPY):
        return files
    for dirpath, dirnames, filenames in os.walk(COPY):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP)
        for name in sorted(filenames):
            if name in SKIP or name.endswith(".pyc"):
                continue
            full = os.path.join(dirpath, name)
            with open(full, "rb") as fh:
                files[os.path.relpath(full, COPY).replace(os.sep, "/")] = fh.read()
    return files


def differences(want: dict[str, bytes], have: dict[str, bytes]) -> list[str]:
    out = [f"missing from the copy: {p}" for p in sorted(set(want) - set(have))]
    out += [f"not in the source: {p}" for p in sorted(set(have) - set(want))]
    out += [f"differs: {p}" for p in sorted(set(want) & set(have)) if want[p] != have[p]]
    return out


def manifest_problems() -> list[str]:
    """The copy against its own manifest (what the app's test checks)."""
    if not os.path.isfile(MANIFEST):
        return ["no MANIFEST.json"]
    with open(MANIFEST, encoding="utf-8") as fh:
        m = json.load(fh)
    have = copied()
    listed = {e["path"]: e["sha256"] for e in m["files"]}
    out = [f"listed, not in the copy: {p}" for p in sorted(set(listed) - set(have))]
    out += [f"in the copy, not listed: {p}" for p in sorted(set(have) - set(listed))]
    out += [f"edited since the sync: {p}" for p in sorted(set(listed) & set(have)) if sha256(have[p]) != listed[p]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from", dest="tree", help="a plugin checkout: its files as they are on disk")
    src.add_argument("--commit", help="a commit of the plugin repo (with --repo)")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"the plugin repo for --commit (default {DEFAULT_REPO})")
    ap.add_argument("--check", action="store_true", help="compare the copy with the source and its manifest; write nothing")
    a = ap.parse_args()

    if a.tree:
        repo = os.path.abspath(os.path.expanduser(a.tree))
        files = from_tree(repo)
        commit = _git(repo, "rev-parse", "HEAD").strip()
        uncommitted = bool(_git(repo, "status", "--porcelain", "--", SOURCE).strip())
    else:
        repo = os.path.abspath(os.path.expanduser(a.repo))
        commit = _git(repo, "rev-parse", "--verify", a.commit + "^{commit}").strip()
        files = from_commit(repo, commit)
        uncommitted = False

    if a.check:
        problems = differences(files, copied()) + manifest_problems()
        for p in problems:
            print(p)
        where = f"{commit[:7]}{' + uncommitted changes' if uncommitted else ''}"
        print(f"{len(problems)} problem(s) against {where}" if problems else f"{len(files)} of {len(files)} files match {where}")
        return 1 if problems else 0

    os.makedirs(COPY, exist_ok=True)
    for rel in set(copied()) - set(files):               # gone from the source: gone from the copy
        os.remove(os.path.join(COPY, *rel.split("/")))
    for rel, data in files.items():
        path = os.path.join(COPY, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)
    for dirpath, dirnames, filenames in sorted(os.walk(COPY), reverse=True):   # empty folders left behind
        if dirpath != COPY and not dirnames and not filenames:
            os.rmdir(dirpath)
    manifest = {
        "about": "Written by scripts/sync_project_page.py. Do not edit this folder: edit web/src/project-page/ in the "
                 "Orbit plugin repo, then run the script again.",
        "plugin_repo": _home(repo), "source": SOURCE, "commit": commit, "uncommitted": uncommitted,
        "files": [{"path": rel, "sha256": sha256(data), "bytes": len(data)} for rel, data in sorted(files.items())],
    }
    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"copied {len(files)} files from {commit[:7]}{' + uncommitted changes' if uncommitted else ''} into "
          f"{os.path.relpath(COPY, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
