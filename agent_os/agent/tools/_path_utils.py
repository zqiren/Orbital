# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared workspace-aware path resolution for the path-taking tools.

Five tools (read/write/edit/glob/grep) used to each carry their own copy of a
private `_resolve_safe` helper. All five had the same bugs:

  * `path.lstrip("/")` + `os.path.join(workspace, path)` — when an agent emits
    an absolute path that already points inside the workspace, this strips
    the leading slash and concatenates again, doubling the workspace prefix.
    Writes silently land at a wrong path; reads return spurious "not found".
  * `resolved.startswith(self._workspace)` without an `os.sep` guard — a
    sibling like `/home/user-foo` shares the string prefix `/home/user` but
    is not inside it.

`resolve_safe(workspace, path)` returns the realpath of `path` interpreted
relative to `workspace`, or `None` if the resolved path falls outside the
workspace. Absolute paths that already point inside the workspace are passed
through (after realpath) without any concatenation. Callers should treat a
`None` return as "outside workspace, reject."
"""

import os


def resolve_safe(workspace: str, path: str) -> str | None:
    """Resolve `path` against `workspace`, returning None if it escapes.

    Behaviour:
      * Absolute `path` inside `workspace` → return its realpath (pass through).
      * Absolute `path` outside `workspace` → return None.
      * Relative `path` → join against workspace realpath, then realpath again
        (resolving symlinks and `..`); return None if the result escapes.
      * `path == "."` → workspace realpath itself.
    """
    workspace_real = os.path.realpath(workspace)

    if os.path.isabs(path):
        candidate = os.path.realpath(path)
    else:
        candidate = os.path.realpath(os.path.join(workspace_real, path))

    # The `+ os.sep` guard is essential: without it, `/home/user-foo` would
    # be accepted as "inside" `/home/user` because the string starts with it.
    if candidate == workspace_real or candidate.startswith(workspace_real + os.sep):
        return candidate
    return None


def remap_orbital(cwd: str, home: str | None, path):
    """Session worktree (2026-12-03): send an ``orbital/`` path to the project.

    A session that works in a git worktree (``cwd``) keeps its project's
    memory, instructions, skills and logs in the PROJECT folder (``home``).
    A path whose first component is ``orbital`` (relative), or an absolute
    path under ``cwd/orbital``, is rewritten to the same place under
    ``home/orbital`` so nothing under ``orbital/`` is ever read from or
    written to the worktree copy. Every other path, and every call without a
    separate ``home``, is returned unchanged.
    """
    if not home or not isinstance(path, str) or not path:
        return path
    if os.path.realpath(home) == os.path.realpath(cwd):
        return path
    if os.path.isabs(path):
        cand = os.path.normpath(path)
        for base in {os.path.normpath(cwd), os.path.realpath(cwd)}:
            orb = os.path.join(base, "orbital")
            if os.path.normcase(cand) == os.path.normcase(orb) or os.path.normcase(cand).startswith(
                    os.path.normcase(orb) + os.sep):
                rest = os.path.relpath(cand, orb)
                return (os.path.join(home, "orbital") if rest == "."
                        else os.path.join(home, "orbital", rest))
        return path
    parts = [p for p in os.path.normpath(path).replace("\\", "/").split("/") if p]
    if parts and parts[0].casefold() == "orbital":
        return os.path.join(home, *parts)
    return path


def resolve_safe_in_session(cwd: str, home: str | None, path: str) -> str | None:
    """``resolve_safe`` for a session's write/edit: inside the working folder,
    or (worktree session) inside the project's ``orbital/``. With no
    separate ``home`` this is exactly ``resolve_safe(cwd, path)``."""
    path = remap_orbital(cwd, home, path)
    resolved = resolve_safe(cwd, path)
    if resolved is None and home and os.path.realpath(home) != os.path.realpath(cwd):
        resolved = resolve_safe(os.path.join(home, "orbital"), path)
    return resolved


def session_orbital_root(cwd: str, home: str | None, path) -> str | None:
    """The project's ``orbital/`` root when a worktree session's (remapped)
    ``path`` lies inside it, so read/glob/grep may reach it; else None."""
    if not home or not isinstance(path, str) or not path:
        return None
    if os.path.realpath(home) == os.path.realpath(cwd):
        return None
    root = os.path.realpath(os.path.join(home, "orbital"))
    cand = os.path.realpath(path if os.path.isabs(path) else os.path.join(cwd, path))
    if cand == root or cand.startswith(root + os.sep):
        return root
    return None


def topic_place(path: str, workspace: str) -> bool | None:
    """May an agent write ``path`` in a project with topics? True for a note
    file or ``_topic.md`` of a topic and for the tray; False for any other
    path under ``orbital/topics/``, where no agent is shown it or Orbital
    keeps it; None outside that folder."""
    from agent_os.agent import topics
    name = topics.page_name_for_path(path, workspace)
    if name is None:
        root = os.path.realpath(topics.topics_dir(workspace))
        return False if os.path.realpath(path).startswith(root + os.sep) else None
    file = name.partition("/")[2]              # of the names Orbital keeps, only the header
    return name == topics.TRAY or file == "_topic" or file[:1] not in ("", "_", ".")


def topic_refusal(path: str, workspace: str) -> str | None:
    """Why Orbital's own tools do not write ``path`` (``topic_place``), or
    None. A page of a project not converted to folders stays editable."""
    from agent_os.agent import topics
    if not topics.active(workspace) or topic_place(path, workspace) is not False:
        return None
    if os.path.dirname(os.path.realpath(path)) == os.path.realpath(topics.topics_dir(workspace)) \
            and topics._read_file(path).fields.get("format") == "1":
        return None
    return ("no agent is shown a note there; a note belongs in orbital/topics/<topic>/<name>.md, "
            "or in orbital/topics/_tray.md when no topic fits")


# Runtime/internal subtrees excluded from CROSS-PROJECT (secondary-root) reads.
# A project's ``orbital/`` holds agent internals (memory, sessions,
# credentials-adjacent material) and ``.git/`` its VCS internals — reference
# means *work product*, not another project's machinery (Spec 12 §3, §7-Q2).
# The primary root (the reader's own workspace) is NOT subject to these.
_SECONDARY_EXCLUDED_COMPONENTS = frozenset({"orbital", ".git"})

# The one exception (2026-11-07): inside an in-scope PROJECT root (a Quick
# Tasks session's scope, never a granted folder) these four memory files are
# readable, so "what are my other projects doing?" can be answered from each
# project's goals and state. Exact files, relative to the project root; the
# rest of ``orbital/`` (sessions, history, ledger, skills, …) stays out.
SECONDARY_MEMORY_FILES = (
    "orbital/instructions/project_goals.md",
    "orbital/PROJECT_STATE.md",
    "orbital/INDEX.md",
    "orbital/DECISIONS.md",
)


def _excluded_in_secondary(candidate_real: str, root_real: str) -> bool:
    """True if ``candidate_real`` (inside ``root_real``) sits under an excluded subtree.

    Case-folded: on a case-insensitive disk ``ORBITAL/`` is ``orbital/``.
    """
    rel = os.path.relpath(candidate_real, root_real)
    return any(part.casefold() in _SECONDARY_EXCLUDED_COMPONENTS
               for part in rel.split(os.sep))


def memory_file_paths(root_real: str) -> list[str]:
    """The allowlisted memory files' paths under the (real) project root; in a
    project with topics, those too (its decisions are there): the tray, the
    list of all topics, and of every topic the lists, ``_topic.md`` and the notes."""
    from agent_os.agent import topics
    out = [os.path.join(root_real, *rel.split("/")) for rel in SECONDARY_MEMORY_FILES]
    if topics.active(root_real):
        folders = [topics.topic_dir(root_real, n) for n in topics.topic_names(root_real)]
        out += [topics.all_path(root_real)] if os.path.isfile(topics.all_path(root_real)) else []
        out += [os.path.join(d, n) for d in folders for n in sorted(os.listdir(d))
                if n == "_topic.md" or topics.is_built(n)]
        out += [p for p in topics.note_files(root_real) if os.path.basename(os.path.dirname(p)) != "history"]
    return out


def is_memory_file(candidate_real: str, root_real: str) -> bool:
    """True if ``candidate_real`` IS one of ``root_real``'s memory files.

    Both sides are realpaths and the match is exact: the real file must sit
    at the allowlisted location. A memory-file name that is a symlink to a
    session log (or out of the root) resolves elsewhere and fails the match,
    and so does a symlinked ``orbital/`` dir.
    """
    from agent_os.agent import topics
    if not candidate_real.startswith(topics.topics_dir(root_real) + os.sep):
        return candidate_real in (os.path.join(root_real, *rel.split("/")) for rel in SECONDARY_MEMORY_FILES)
    # By its place, not by listing every note: a search asks this once per file.
    if not topics.active(root_real):
        return False
    name = topics.page_name_for_path(candidate_real, root_real)
    return candidate_real == topics.all_path(root_real) or bool(name) and candidate_real == os.path.join(topics.topics_dir(root_real), *f"{name}.md".split("/"))


def hidden_in_secondary(candidate_real: str, root_real: str, *,
                        memory_ok: bool = False) -> bool:
    """True when a secondary root's path must not be shown: under ``orbital/``
    or ``.git/``, unless ``memory_ok`` and it is one of the memory files."""
    if not _excluded_in_secondary(candidate_real, root_real):
        return False
    return not (memory_ok and is_memory_file(candidate_real, root_real))


def real_memory_roots(memory_roots) -> set[str]:
    """Realpaths of an optional memory-roots iterable (None → empty)."""
    return {os.path.realpath(r) for r in (memory_roots or ()) if r}


def resolve_safe_read(roots: list[str], path: str, *,
                      open_reads: bool = False,
                      memory_roots=None) -> str | None:
    """Resolve ``path`` for READ against a list of roots, or None if it escapes.

    ``roots[0]`` is the primary workspace; the rest are read-only reference
    roots (other projects, or folders the user granted). Semantics:

      * Relative ``path`` resolves against the PRIMARY root only (never a
        secondary) — same containment as :func:`resolve_safe`.
      * Absolute ``path`` passes if it lands inside ANY root (realpath + the
        ``os.sep`` guard). Inside a SECONDARY root, paths under ``orbital/`` or
        ``.git/`` are rejected (agent internals, not work product) — except
        the :data:`SECONDARY_MEMORY_FILES` of a root listed in
        ``memory_roots`` (the in-scope projects of a Quick Tasks session).
      * ``open_reads=True`` (spec 117 D3, a project with safe mode OFF): an
        absolute path is returned as its realpath with NO containment check —
        the shell can run ``rg /`` in that project, so confining the read
        tools would be theatre. Relative paths are still workspace-bound.

    With a single-element ``roots`` list and the default ``open_reads`` this
    is byte-identical to ``resolve_safe(roots[0], path)``.
    """
    if not roots:
        return None
    primary_real = os.path.realpath(roots[0])

    if not os.path.isabs(path):
        candidate = os.path.realpath(os.path.join(primary_real, path))
        if candidate == primary_real or candidate.startswith(primary_real + os.sep):
            return candidate
        return None

    candidate = os.path.realpath(path)
    if open_reads:
        return candidate
    # Primary root first — no exclusions (it's the reader's own workspace).
    if candidate == primary_real or candidate.startswith(primary_real + os.sep):
        return candidate
    # Secondary roots — allow if contained, minus excluded internal subtrees.
    memory_reals = real_memory_roots(memory_roots)
    for root in roots[1:]:
        root_real = os.path.realpath(root)
        if candidate == root_real or candidate.startswith(root_real + os.sep):
            if hidden_in_secondary(candidate, root_real,
                                   memory_ok=root_real in memory_reals):
                return None
            return candidate
    return None


# --- Spec 117 §3.4 — the read tools say which mode they are in -------------
#
# The shell is open or sandboxed per project, and the read tools follow it.
# The mode is a per-call callback (a Settings flip applies on the next tool
# call, no restart), so the tools expose their mode-dependent text through
# ``schema()`` rather than a fixed attribute. ``OPEN_READS_SENTENCE`` is the
# sentence the spec names; the safe-mode text is today's, byte-identical.
OPEN_READS_SENTENCE = (
    "Absolute paths anywhere on this computer are allowed; relative paths "
    "are inside your workspace."
)
OPEN_READS_PATH_SENTENCE = (
    "Relative paths resolve inside your workspace; an absolute path may "
    "point anywhere on this computer."
)


def open_reads_active(cb) -> bool:
    """Evaluate an optional ``open_reads`` callback; failures mean safe mode."""
    if cb is None:
        return False
    try:
        return bool(cb())
    except Exception:
        return False

