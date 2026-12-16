# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A session's git worktree: the one module that runs git for it.

A session of a git project may work in a git worktree instead of the
project folder. The session's ``session_start`` meta then carries
``worktree: {"path", "branch", "orbital", "base", "base_branch"}`` (``path`` is the
session's working folder: the worktree root plus the project folder's
place inside its repository). Everything else about the session (its
JSONL, the project's ``orbital/`` memory) stays in the project folder.

Every function here is blocking (subprocess with a timeout) and is called
off the event loop. git is not bundled: when no ``git`` binary is found
every query answers "not available" and nothing is offered.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass

from agent_os.utils.subprocess_flags import win_no_window_flags

logger = logging.getLogger(__name__)

GIT_TIMEOUT = 15.0
# `git worktree add` checks out a whole tree; a large repository needs longer.
ADD_TIMEOUT = 120.0
BRANCH_PREFIX = "orbital/"
INCLUDE_FILE = ".worktreeinclude"
_SLUG_MAX = 40


# --------------------------------------------------------------------------
# Running git
# --------------------------------------------------------------------------

def git_binary() -> str | None:
    """The ``git`` on PATH, or None (git may be missing on Windows)."""
    return shutil.which("git")


def git_available() -> bool:
    return git_binary() is not None


def run_git(cwd: str, *args: str, timeout: float = GIT_TIMEOUT) -> subprocess.CompletedProcess | None:
    """``git -C cwd args…``; None when git is missing, cannot start, or times out."""
    binary = git_binary()
    if binary is None:
        return None
    try:
        return subprocess.run(
            [binary, "-C", cwd, *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, stdin=subprocess.DEVNULL,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"},
            creationflags=win_no_window_flags())
    except (OSError, subprocess.SubprocessError, ValueError):
        logger.debug("git %s failed in %s", args[:2], cwd, exc_info=True)
        return None


def _out(cwd: str, *args: str) -> str | None:
    res = run_git(cwd, *args)
    if res is None or res.returncode != 0:
        return None
    return res.stdout


def _key(path: str) -> str:
    """Comparable form of a path: realpath, case-folded where the disk is."""
    return os.path.normcase(os.path.realpath(path))


def _inside(child: str, parent: str) -> bool:
    c, p = _key(child), _key(parent)
    return c == p or c.startswith(p.rstrip(os.sep) + os.sep)


# --------------------------------------------------------------------------
# The repository a folder is in
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RepoInfo:
    toplevel: str      # root of the checkout holding the folder
    common_dir: str    # the repository's shared .git dir (same for every worktree)
    rel: str           # the folder relative to ``toplevel`` ("" at the root)
    has_commits: bool


def repo_info(folder: str) -> RepoInfo | None:
    """The git repository holding ``folder``, or None (not a repo, no git)."""
    if not folder or not os.path.isdir(folder):
        return None
    out = _out(folder, "rev-parse", "--path-format=absolute",
               "--show-toplevel", "--git-common-dir")
    if out is None:
        return None
    lines = out.strip().splitlines()
    if len(lines) < 2:
        return None
    top, common = os.path.normpath(lines[0]), os.path.normpath(lines[1])
    try:
        rel = os.path.relpath(os.path.realpath(folder), os.path.realpath(top))
    except ValueError:
        return None
    if rel == ".":
        rel = ""
    if rel.startswith(".."):
        return None
    head = run_git(folder, "rev-parse", "--verify", "--quiet", "HEAD")
    has_commits = head is not None and head.returncode == 0
    return RepoInfo(top, common, rel, has_commits)


def list_worktrees(folder: str) -> list[dict]:
    """``git worktree list --porcelain`` of the repo holding ``folder``:
    ``[{"root", "branch", "head", "main"}]`` (the main checkout first).
    Bare and prunable (folder gone) entries are left out."""
    out = _out(folder, "worktree", "list", "--porcelain")
    if out is None:
        return []
    items: list[dict] = []
    cur: dict | None = None
    for line in out.splitlines() + [""]:
        if not line.strip():
            if cur and cur.get("root") and not cur.get("bare") and not cur.get("prunable"):
                items.append(cur)
            cur = None
            continue
        if cur is None:
            cur = {}
        key, _, val = line.partition(" ")
        if key == "worktree":
            cur["root"] = os.path.normpath(val)
        elif key == "HEAD":
            cur["head"] = val
        elif key == "branch":
            cur["branch"] = val[len("refs/heads/"):] if val.startswith("refs/heads/") else val
        elif key == "bare":
            cur["bare"] = True
        elif key == "prunable":
            cur["prunable"] = True
        elif key == "detached":
            cur["branch"] = None
    for i, it in enumerate(items):
        it["main"] = i == 0
        it.setdefault("branch", None)
        it.pop("bare", None)
    return [it for it in items if os.path.isdir(it["root"])]


def worktree_options(project_folder: str) -> dict:
    """What the composer's working-folder control offers for this project.

    ``{"available": False}`` when the folder is not in a git repository or
    no git is found (the control is not shown). Otherwise
    ``{"available": True, "can_create": bool, "worktrees": [{"path",
    "branch", "main"}]}`` — every other checkout of the repository, as the
    working folder a session would get there (the checkout root joined with
    the project folder's place in the repo). ``can_create`` is False for a
    repository with no commit (a worktree needs one).
    """
    info = repo_info(project_folder)
    if info is None:
        return {"available": False}
    own = _key(info.toplevel)
    options = []
    for wt in list_worktrees(project_folder):
        if _key(wt["root"]) == own:
            continue
        path = os.path.join(wt["root"], info.rel) if info.rel else wt["root"]
        if not os.path.isdir(path):
            continue
        options.append({"path": path, "branch": wt.get("branch"), "main": bool(wt.get("main"))})
    return {"available": True, "can_create": info.has_commits, "worktrees": options}


def existing_worktree_meta(project_folder: str, path: str) -> dict | None:
    """The ``worktree`` meta for choosing an existing checkout at ``path``, or
    None when it is not one of this repository's other checkouts."""
    if not path:
        return None
    for opt in worktree_options(project_folder).get("worktrees", []):
        if _key(opt["path"]) == _key(path):
            return {"path": opt["path"], "branch": opt.get("branch"), "orbital": False}
    return None


# --------------------------------------------------------------------------
# What is checked out in a session's worktree now (the branch mark)
# --------------------------------------------------------------------------

_SHORT_SHA = 7
_HEX = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def _head_file(path: str) -> str | None:
    """The HEAD file of the checkout holding ``path``: ``<root>/.git/HEAD``
    for a main checkout, the linked worktree's own gitdir ``HEAD`` when
    ``<root>/.git`` is a ``gitdir: …`` file. None when nothing is found."""
    cur = os.path.abspath(path)
    for _ in range(64):
        dot = os.path.join(cur, ".git")
        if os.path.isdir(dot):
            return os.path.join(dot, "HEAD")
        if os.path.isfile(dot):
            with open(dot, "r", encoding="utf-8", errors="replace") as fh:
                first = fh.readline().strip()
            if not first.startswith("gitdir:"):
                return None
            gitdir = first[len("gitdir:"):].strip()
            if not os.path.isabs(gitdir):
                gitdir = os.path.join(cur, gitdir)
            return os.path.join(gitdir, "HEAD")
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent
    return None


def current_branch(worktree: dict | None, *, git_ok: bool | None = None) -> str | None:
    """What a session's worktree has checked out now, for display: the branch
    name, or a short commit id for a detached HEAD. The agent may rename or
    switch the branch in its shell; the saved ``branch`` never changes.

    Reads the checkout's HEAD file (no git process; a few small file reads).
    Falls back to the saved ``branch`` when the folder is gone, git is not
    available, or HEAD cannot be read. Blocking: call off the event loop.
    The saved record is not touched (cleanup deletes the ``orbital/…``
    branch by its saved name). ``git_ok``: a caller's one ``git_available()``
    answer for a whole list."""
    if not isinstance(worktree, dict):
        return None
    saved = worktree.get("branch") if isinstance(worktree.get("branch"), str) else None
    path = worktree.get("path")
    if git_ok is None:
        git_ok = git_available()
    if not git_ok or not isinstance(path, str) or not path or not os.path.isdir(path):
        return saved
    try:
        head = _head_file(path)
        if head is None:
            return saved
        with open(head, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read(512).strip()
    except OSError:
        return saved
    if text.startswith("ref:"):
        ref = text[len("ref:"):].strip()
        name = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else ref
        if name and name != ".invalid":
            return name
        # A reftable repository keeps HEAD in its tables (the file holds
        # ``refs/heads/.invalid``): ask git, which is rare enough to spawn.
        out = (_out(path, "rev-parse", "--abbrev-ref", "HEAD") or "").strip()
        if out == "HEAD":
            out = (_out(path, "rev-parse", f"--short={_SHORT_SHA}", "HEAD") or "").strip()
        return out or saved
    if _HEX.fullmatch(text):
        return text[:_SHORT_SHA]
    return saved


def live_branches(rows: list[dict]) -> list[dict]:
    """Session list rows with each ``worktree`` mark's branch read live by
    :func:`current_branch`. Each such row gets a NEW ``worktree`` dict: the
    rows may share it with a cached list entry, which must keep the saved
    name. Rows without a worktree are returned as they are. Blocking."""
    git_ok: bool | None = None
    for row in rows:
        wt = row.get("worktree") if isinstance(row, dict) else None
        if isinstance(wt, dict) and isinstance(wt.get("path"), str):
            if git_ok is None:
                git_ok = git_available()
            row["worktree"] = {"path": wt["path"], "branch": current_branch(wt, git_ok=git_ok)}
    return rows


# --------------------------------------------------------------------------
# New worktree
# --------------------------------------------------------------------------

def slugify(text: str | None, fallback: str) -> str:
    """A short branch-safe slug of ``text`` (ASCII words), else ``fallback``."""
    raw = unicodedata.normalize("NFKD", text or "")
    raw = raw.encode("ascii", "ignore").decode("ascii").lower()
    words = re.findall(r"[a-z0-9]+", raw)
    slug = ""
    for w in words:
        nxt = f"{slug}-{w}" if slug else w
        if len(nxt) > _SLUG_MAX:
            break
        slug = nxt
    if not slug:
        slug = re.sub(r"[^a-z0-9]+", "-", (fallback or "session").lower()).strip("-")[:_SLUG_MAX]
    return slug or "session"


def worktrees_home(data_dir: str, project_id: str) -> str:
    """Where Orbital keeps the worktrees it creates for a project:
    ``{data_dir}/worktrees/<project id>`` (outside every repository)."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", project_id or "project")
    return os.path.join(os.path.abspath(data_dir), "worktrees", safe)


def _branch_exists(cwd: str, branch: str) -> bool:
    res = run_git(cwd, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}")
    return res is not None and res.returncode == 0


class WorktreeError(RuntimeError):
    """A new worktree could not be made; the message is git's own words."""


def create_worktree(project_folder: str, *, data_dir: str, project_id: str,
                    first_message: str | None, session_id: str) -> dict:
    """``git worktree add -b orbital/<slug> <path> HEAD`` for a new session.

    The branch name is a slug of the first message (else of the session id),
    made unique with the session id's tail when it is taken. The worktree
    goes under :func:`worktrees_home`, never inside the repository or under
    ``orbital/``. Then the paths listed in the repo's ``.worktreeinclude``
    that git ignores are copied in. Returns the session's ``worktree`` meta.
    Raises :class:`WorktreeError`.
    """
    info = repo_info(project_folder)
    if info is None:
        raise WorktreeError("not a git repository, or git is not available")
    if not info.has_commits:
        raise WorktreeError("the repository has no commit yet")
    base = (_out(info.toplevel, "rev-parse", "HEAD") or "").strip()
    base_branch = (_out(info.toplevel, "symbolic-ref", "--quiet", "--short", "HEAD") or "").strip() or None
    home = worktrees_home(data_dir, project_id)
    if _inside(home, info.toplevel) or _inside(home, os.path.join(project_folder, "orbital")):
        raise WorktreeError("the worktree folder would be inside the repository")
    slug = slugify(first_message, session_id)
    tail = re.sub(r"[^a-z0-9]", "", (session_id or "").lower())[-6:] or "x"
    candidates = [slug, f"{slug}-{tail}"] + [f"{slug}-{tail}-{n}" for n in range(2, 20)]
    branch = root = None
    for cand in candidates:
        b, r = BRANCH_PREFIX + cand, os.path.join(home, cand)
        if not _branch_exists(info.toplevel, b) and not os.path.lexists(r):
            branch, root = b, r
            break
    if branch is None:
        raise WorktreeError("no free branch name")
    os.makedirs(home, exist_ok=True)
    res = run_git(info.toplevel, "worktree", "add", "-b", branch, root, base, timeout=ADD_TIMEOUT)
    if res is None:
        raise WorktreeError("git did not answer")
    if res.returncode != 0:
        raise WorktreeError((res.stderr or res.stdout or "git worktree add failed").strip())
    copy_included(info.toplevel, root)
    path = os.path.join(root, info.rel) if info.rel else root
    os.makedirs(path, exist_ok=True)
    meta = {"path": path, "branch": branch, "orbital": True, "base": base}
    if base_branch:
        meta["base_branch"] = base_branch
    return meta


def copy_included(repo_root: str, worktree_root: str) -> list[str]:
    """Copy the git-ignored paths listed in ``repo_root/.worktreeinclude``
    (literal paths, one per line, ``#`` comments) into the new worktree.
    Missing, tracked, escaping or already-present paths are skipped. No file
    means nothing is copied. Returns the copied relative paths."""
    listing = os.path.join(repo_root, INCLUDE_FILE)
    try:
        with open(listing, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return []
    copied: list[str] = []
    for line in lines:
        rel = line.strip().strip("/").replace("\\", "/")
        if not rel or rel.startswith("#"):
            continue
        src = os.path.join(repo_root, *rel.split("/"))
        dst = os.path.join(worktree_root, *rel.split("/"))
        if not os.path.lexists(src) or not _inside(src, repo_root) or os.path.lexists(dst):
            continue
        ignored = run_git(repo_root, "check-ignore", "-q", "--", rel)
        if ignored is None or ignored.returncode != 0:
            continue  # tracked (it is in the checkout already) or not ignored
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.isdir(src) and not os.path.islink(src):
                shutil.copytree(src, dst, symlinks=True)
            else:
                shutil.copy2(src, dst, follow_symlinks=False)
            copied.append(rel)
        except OSError:
            logger.warning("worktree: could not copy %s", rel, exc_info=True)
    return copied


# --------------------------------------------------------------------------
# Removal on delete — never loses work
# --------------------------------------------------------------------------

def removal_verdict(meta: dict) -> str:
    """Whether an Orbital-made worktree may go: ``"remove"``, or why not
    (``"not_orbital"``, ``"missing"``, ``"no_git"``, ``"dirty"``,
    ``"unmerged"``). Removable = no uncommitted or untracked change AND its
    branch is merged into the base or pushed to a remote."""
    if not isinstance(meta, dict) or meta.get("orbital") is not True:
        return "not_orbital"
    path = meta.get("path")
    branch = meta.get("branch")
    if not isinstance(path, str) or not os.path.isdir(path):
        return "missing"
    if not git_available():
        return "no_git"
    status = run_git(path, "status", "--porcelain", "--untracked-files=all")
    if status is None or status.returncode != 0:
        return "no_git"
    if status.stdout.strip():
        return "dirty"
    tip = (_out(path, "rev-parse", "HEAD") or "").strip()
    if not tip:
        return "no_git"
    merged = False
    targets = [t for t in (meta.get("base_branch"), meta.get("base")) if isinstance(t, str) and t]
    for target in targets:
        if target == meta.get("base_branch") and not _branch_exists(path, target):
            continue
        res = run_git(path, "merge-base", "--is-ancestor", tip, target)
        if res is not None and res.returncode == 0:
            merged = True
            break
    if not merged:
        remotes = _out(path, "for-each-ref", "--contains", tip, "--format=%(refname)", "refs/remotes")
        merged = bool(remotes and remotes.strip())
    if not merged:
        return "unmerged"
    if not isinstance(branch, str) or not branch:
        return "remove"
    return "remove"


def remove_worktree(meta: dict) -> str:
    """Remove an Orbital-made worktree when :func:`removal_verdict` allows it
    (``git worktree remove`` and ``git branch -d``, never forced). Returns
    the verdict, or ``"removed"``."""
    verdict = removal_verdict(meta)
    if verdict != "remove":
        return verdict
    path = meta["path"]
    root = (_out(path, "rev-parse", "--show-toplevel") or "").strip() or path
    common = (_out(path, "rev-parse", "--path-format=absolute", "--git-common-dir") or "").strip()
    # Run from the main repository, not from inside the folder being removed.
    anchor = os.path.dirname(common) if common and os.path.basename(common) == ".git" else common
    if not anchor or not os.path.isdir(anchor):
        return "no_git"
    res = run_git(anchor, "worktree", "remove", root)
    if res is None or res.returncode != 0:
        logger.info("worktree: kept %s (%s)", root, (res.stderr if res else "no git").strip())
        return "dirty"
    branch = meta.get("branch")
    if isinstance(branch, str) and branch.startswith(BRANCH_PREFIX):
        run_git(anchor, "branch", "-d", branch)  # refuses an unmerged branch
    return "removed"


def _merge_targets(path: str, meta: dict) -> list[str]:
    """The refs :func:`removal_verdict` counts a commit as merged into: the
    base branch (when it still exists) and the base commit."""
    out: list[str] = []
    base_branch = meta.get("base_branch")
    if isinstance(base_branch, str) and base_branch and _branch_exists(path, base_branch):
        out.append(f"refs/heads/{base_branch}")
    base = meta.get("base")
    if isinstance(base, str) and base:
        out.append(base)
    return out


def worktree_state(meta: dict) -> dict | None:
    """What an Orbital-made worktree still holds, for the delete dialog:
    ``{"branch", "uncommitted", "unmerged", "removable"}``. ``uncommitted``
    counts ``git status --porcelain`` entries (untracked files one by one,
    as :func:`removal_verdict` reads them); ``unmerged`` counts the commits
    of its HEAD that are neither in the base (branch or commit) nor on any
    remote, so it is 0 exactly when the verdict calls the work merged.
    ``removable``: the verdict says ``"remove"``. None for a worktree Orbital
    did not make, a folder that is gone, or no git. Blocking (git)."""
    if not isinstance(meta, dict) or meta.get("orbital") is not True:
        return None
    path = meta.get("path")
    if not isinstance(path, str) or not os.path.isdir(path) or not git_available():
        return None
    status = run_git(path, "status", "--porcelain", "--untracked-files=all")
    if status is None or status.returncode != 0:
        return None
    uncommitted = sum(1 for line in status.stdout.splitlines() if line.strip())
    tip = (_out(path, "rev-parse", "HEAD") or "").strip()
    if not tip:
        return None
    count = run_git(path, "rev-list", "--count", tip, "--not",
                    *_merge_targets(path, meta), "--remotes")
    if count is None or count.returncode != 0:
        return None
    try:
        unmerged = int(count.stdout.strip() or "0")
    except ValueError:
        return None
    branch = current_branch(meta, git_ok=True) or meta.get("branch")
    return {"branch": branch if isinstance(branch, str) else None,
            "uncommitted": uncommitted, "unmerged": unmerged,
            "removable": removal_verdict(meta) == "remove"}


def force_remove_worktree(meta: dict) -> str:
    """Remove an Orbital-made worktree even with unfinished work: ``git
    worktree remove --force`` and ``git branch -D`` of its ``orbital/…``
    branch, run from the main repository. Only on the user's explicit ask
    (the delete dialog's checkbox). ``meta`` is the session's stored record,
    never a client path. Refuses anything that is not a linked worktree of
    its repository. Returns ``"removed"`` or why not (``"not_orbital"``,
    ``"missing"``, ``"no_git"``, ``"kept"``)."""
    if not isinstance(meta, dict) or meta.get("orbital") is not True:
        return "not_orbital"
    path = meta.get("path")
    if not isinstance(path, str) or not os.path.isdir(path):
        return "missing"
    if not git_available():
        return "no_git"
    root = (_out(path, "rev-parse", "--show-toplevel") or "").strip()
    common = (_out(path, "rev-parse", "--path-format=absolute", "--git-common-dir") or "").strip()
    anchor = os.path.dirname(common) if common and os.path.basename(common) == ".git" else common
    if not root or not anchor or not os.path.isdir(anchor):
        return "no_git"
    # Only a linked worktree of that repository, never its main checkout.
    linked = [w for w in list_worktrees(anchor) if not w.get("main")]
    if not any(_key(w["root"]) == _key(root) for w in linked) or _key(root) == _key(anchor):
        return "kept"
    res = run_git(anchor, "worktree", "remove", "--force", root)
    if res is None or res.returncode != 0:
        logger.info("worktree: could not force-remove %s (%s)", root,
                    (res.stderr if res else "no git").strip())
        return "kept"
    branch = meta.get("branch")
    if isinstance(branch, str) and branch.startswith(BRANCH_PREFIX):
        run_git(anchor, "branch", "-D", branch)
    return "removed"


# --------------------------------------------------------------------------
# A linked worktree of a project's repository
# --------------------------------------------------------------------------

def main_checkout_folder(folder: str) -> str | None:
    """For a folder inside a LINKED worktree, the same place in the
    repository's main checkout (git common dir test); None otherwise."""
    from agent_os.onboarding.history import git_main_root
    info = repo_info(folder)
    if info is None:
        return None
    main_root = git_main_root(folder)
    if not main_root or _key(main_root) == _key(info.toplevel):
        return None
    return os.path.join(main_root, info.rel) if info.rel else main_root


def project_for_worktree(projects: list[dict], folder: str) -> dict | None:
    """The project whose folder is the main-checkout twin of ``folder`` when
    ``folder`` is a linked worktree (the user's own ``git worktree add``)."""
    twin = main_checkout_folder(folder)
    if twin is None:
        return None
    want = _key(twin)
    for p in projects:
        ws = p.get("workspace") if isinstance(p, dict) else None
        if isinstance(ws, str) and ws and not p.get("is_scratch") and _key(ws) == want:
            return p
    return None


def move_verdict(worktree: dict | None, to_folder: str) -> str:
    """Moving a session that works in ``worktree`` to a project at
    ``to_folder`` (spec 180 move). ``"none"``: no worktree. ``"drop"``: the
    worktree folder is gone, or IS the destination's folder; the session
    works in the destination's folder and nothing is left behind.
    ``"keep"``: the worktree is the same place in the destination's
    repository (one of its other checkouts); the session goes on there.
    ``"refuse"``: anything else (another repository, no git): the work in
    the worktree would be left where nothing points at it. Blocking (git)."""
    path = worktree.get("path") if isinstance(worktree, dict) else None
    if not isinstance(path, str) or not path:
        return "none"
    if not os.path.isdir(path) or _key(path) == _key(to_folder):
        return "drop"
    return "keep" if existing_worktree_meta(to_folder, path) is not None else "refuse"


def worktree_meta_for_cwd(project_folder: str, cwd: str | None) -> dict | None:
    """An imported session's working folder: ``cwd`` when it is one of the
    project repository's other checkouts and still exists, else None."""
    if not cwd or not os.path.isdir(cwd) or _key(cwd) == _key(project_folder):
        return None
    return existing_worktree_meta(project_folder, cwd)
