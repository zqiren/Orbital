# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""GrepTool — search for text content within workspace files using ripgrep.

Read-only. Auto-approved under all autonomy presets. Paths are validated against
the workspace root before ripgrep is invoked.

Ripgrep binary resolution:
    1. PyInstaller bundle — sys._MEIPASS/agent_os/vendor/rg/{platform}/rg[.exe]
    2. Dev source tree — agent_os/vendor/rg/{platform}/rg[.exe]
    3. Legacy fallback paths (agent_os/vendor/rg/rg, .../macos/rg)
    4. System PATH via shutil.which("rg")
    5. Graceful error if none are available

On macOS the platform subdir is arch-specific: macos-arm64 or macos-x86_64.
Windows installers bundle ripgrep via agent_os/desktop/agentos.spec datas;
macOS installers bundle both arches via agentos-macos.spec.
"""

import fnmatch
import logging
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from agent_os.utils.subprocess_flags import win_no_window_flags

from ._path_utils import (
    OPEN_READS_PATH_SENTENCE,
    OPEN_READS_SENTENCE,
    hidden_in_secondary,
    is_memory_file,
    memory_file_paths,
    open_reads_active,
    real_memory_roots,
    remap_orbital,
    resolve_safe_read,
    session_orbital_root,
)
from .base import Tool, ToolResult

logger = logging.getLogger(__name__)

_MAX_MATCHES = 100
_MAX_COLUMNS = 500
_MAX_COUNT_PER_FILE = 50
_TIMEOUT_SECONDS = 10
# Windows allows 32,767 characters for one command. This is for the file names
# alone; the rest is left for rg's own path, the flags and the pattern.
_MAX_TARGET_CHARS = 16_000


def _macos_arch_subdir() -> str:
    """Return the macos-{arch} subdirectory name for the current machine."""
    # FOLLOW-UP: x86_64 (Intel) path has not been smoke-tested on Intel hardware
    # yet — ad-hoc signed binary vendored and bundled, runtime selection covers
    # it, but end-to-end grep on an Intel Mac is still pending. Remove this
    # comment once verified.
    machine = platform.machine()
    if machine == "arm64":
        return "macos-arm64"
    if machine == "x86_64":
        return "macos-x86_64"
    return f"macos-{machine}"


def _find_ripgrep() -> str | None:
    """Locate ripgrep binary. Order: PyInstaller bundle, dev vendor dir, system PATH."""
    if sys.platform == "win32":
        # Windows: flat windows/ layout, rg.exe also kept at vendor root for legacy.
        names = ["rg.exe", "windows/rg.exe"]
    elif sys.platform == "darwin":
        arch_dir = _macos_arch_subdir()
        # Prefer the arch-specific dir; keep legacy paths for backward compat.
        names = [f"{arch_dir}/rg", "rg", "macos/rg"]
    else:
        names = ["rg", "linux/rg"]

    search_roots: list[Path] = []

    # 1. PyInstaller frozen bundle — datas=[] entries get extracted here
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        search_roots.append(Path(meipass) / "agent_os" / "vendor" / "rg")

    # 2. Dev source tree — walk up from this file to agent_os/vendor/rg/
    here = Path(__file__).resolve()
    search_roots.append(here.parent.parent.parent / "vendor" / "rg")

    for root in search_roots:
        if not root.is_dir():
            continue
        for name in names:
            candidate = root / name
            if candidate.is_file() and os.access(str(candidate), os.X_OK):
                logger.info(
                    "[ripgrep] resolved to: %s (arch=%s, frozen=%s)",
                    candidate, platform.machine(), bool(meipass),
                )
                return str(candidate)

    # 3. System PATH
    fallback = shutil.which("rg")
    if fallback:
        logger.info("[ripgrep] falling back to system PATH: %s", fallback)
    return fallback


# Public alias so other modules (e.g. workspace_scan) can reuse the vendored
# ripgrep resolution logic without importing a private symbol.
def find_ripgrep() -> str | None:
    """Public wrapper around the vendored-ripgrep resolver."""
    return _find_ripgrep()


class GrepTool(Tool):
    """Search for text content across workspace files using ripgrep."""

    def __init__(self, workspace: str,
                 read_roots: Callable[[], list[str]] | None = None,
                 root_labels: Callable[[], dict[str, str]] | None = None,
                 open_reads: Callable[[], bool] | None = None,
                 cross_project: bool | None = None,
                 memory_roots: Callable[[], list[str]] | None = None,
                 memory_home: str | None = None):
        # Session worktree: an explicit orbital/ path searches the project's
        # copy; None = unchanged.
        self._memory_home = memory_home
        # ``cross_project`` picks the LLM-facing text: the scratch (Quick
        # Tasks) wording that names other in-scope projects, or the normal
        # single-root wording. Defaults to "a root callable was given" so
        # existing callers are unchanged; spec 117 wires a root callable for
        # EVERY project (granted portals, D7) and passes False for normal ones.
        if cross_project is None:
            cross_project = read_roots is not None
        self._workspace = os.path.realpath(workspace)
        # Callables (evaluated per call) so per-session scope changes apply on
        # the next call. None → single-root, byte-identical to normal projects.
        self._read_roots = read_roots
        self._root_labels = root_labels
        # Spec 117 D3: safe mode OFF → an explicit absolute path may point
        # anywhere on disk. The DEFAULT root list (an unscoped search) is the
        # same in both modes so it stays fast and relevant.
        self._open_reads = open_reads
        # In-scope project roots whose memory files are searched (Quick Tasks).
        self._memory_roots = memory_roots
        self.name = "grep"
        self.description = (
            "Search for text within workspace files using ripgrep. "
            "Supports regex by default, or literal matches via fixed_strings. "
            "Returns matches in 'path:line:content' format, capped at 100 matches."
        )
        if not cross_project:
            path_desc = "Directory or file within your workspace, relative to workspace root (e.g. 'src' or 'docs/notes.md'). Defaults to workspace root. Do NOT start with '/'."
        else:
            path_desc = (
                "Directory or file to search. Relative paths stay in YOUR workspace; "
                "by default ALL in-scope project workspaces are searched and "
                "cross-project matches are prefixed with [project: <name>]."
            )
        self.parameters = {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Search pattern (regex by default)",
                },
                "path": {
                    "type": "string",
                    "description": path_desc,
                },
                "glob_filter": {
                    "type": "string",
                    "description": "Optional glob to limit files searched (ripgrep -g flag, e.g. '*.py')",
                },
                "fixed_strings": {
                    "type": "boolean",
                    "description": "Treat pattern as a literal string, not regex (ripgrep -F flag)",
                },
            },
            "required": ["pattern"],
        }

    def schema(self) -> dict:
        """Spec 117 §3.4 — the LLM-facing text follows the project's mode."""
        if not open_reads_active(self._open_reads):
            return super().schema()
        params = {**self.parameters, "properties": dict(self.parameters["properties"])}
        params["properties"]["path"] = {
            **params["properties"]["path"],
            "description": (
                f"Directory or file to search. {OPEN_READS_PATH_SENTENCE} "
                "Defaults to your workspace."
            ),
        }
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": f"{self.description} {OPEN_READS_SENTENCE}",
                "parameters": params,
            },
        }

    def execute(self, **arguments) -> ToolResult:
        try:
            pattern = arguments.get("pattern")
            if not pattern or not isinstance(pattern, str):
                return ToolResult(content="Error: 'pattern' argument is required")

            roots = self._read_roots() if self._read_roots else [self._workspace]
            if not roots:
                roots = [self._workspace]
            primary_real = os.path.realpath(roots[0])
            secondary_reals = [os.path.realpath(r) for r in roots[1:]]
            labels = self._root_labels() if self._root_labels else {}
            memory_list = self._memory_roots() if self._memory_roots else None
            memory_reals = real_memory_roots(memory_list)

            path_arg = remap_orbital(self._workspace, self._memory_home, arguments.get("path", "."))
            orbital_root = session_orbital_root(self._workspace, self._memory_home, path_arg)
            if orbital_root is not None and orbital_root not in secondary_reals:
                roots = [*roots, orbital_root]
                secondary_reals = [*secondary_reals, orbital_root]
                labels = {**labels, orbital_root: orbital_root}
            if path_arg not in (".", "", None):
                resolved = resolve_safe_read(
                    roots, path_arg, open_reads=open_reads_active(self._open_reads),
                    memory_roots=memory_list)
                if resolved is None:
                    return ToolResult(content=f"Error: path outside workspace: {path_arg}")
                if not os.path.exists(resolved):
                    return ToolResult(content=f"Error: path not found: {path_arg}")
                search_dirs = [resolved]
            else:
                search_dirs = [primary_real] + secondary_reals

            rg = _find_ripgrep()
            if rg is None:
                return ToolResult(
                    content="Error: ripgrep not found. Install ripgrep or ensure the "
                    "bundled binary exists at agent_os/vendor/rg/."
                )

            fixed = bool(arguments.get("fixed_strings"))
            glob_filter = arguments.get("glob_filter")
            glob_filter = glob_filter if isinstance(glob_filter, str) and glob_filter else None

            primary_lines: list[str] = []
            secondary_lines: dict[str, list[str]] = {r: [] for r in secondary_reals}
            total = 0
            truncated = False
            hard_error: tuple[int, str] | None = None

            for search_dir, owner, is_secondary, memory_ok, run in self._jobs(
                    search_dirs, primary_real, secondary_reals, memory_reals, glob_filter):
                targets, exclude_internal, named = run
                rc, stdout, stderr = self._run_rg(
                    rg, targets, pattern, fixed=fixed,
                    glob_filter=None if named else glob_filter,
                    exclude_internal=exclude_internal, with_filename=named,
                )
                if rc is None:  # timeout / exec failure
                    return ToolResult(content=stderr)
                if rc == 1:
                    continue  # no matches in this root
                if rc >= 2:
                    hard_error = (rc, stderr)
                    continue

                for line in stdout.splitlines():
                    parts = _split_rg_line(line)
                    if parts is None:
                        (secondary_lines[owner] if is_secondary else primary_lines).append(
                            line[:_MAX_COLUMNS]
                        )
                    else:
                        abs_path, lineno, content = parts
                        if is_secondary:
                            # Defence in depth: rg already excludes these globs,
                            # but never surface another project's internals.
                            if hidden_in_secondary(os.path.realpath(abs_path), owner,
                                                   memory_ok=memory_ok):
                                continue
                            secondary_lines[owner].append(f"{abs_path}:{lineno}:{content}")
                        else:
                            try:
                                rel_path = os.path.relpath(abs_path, primary_real)
                            except ValueError:
                                rel_path = abs_path
                            primary_lines.append(
                                f"{rel_path.replace(os.sep, '/')}:{lineno}:{content}"
                            )
                    total += 1
                    if total >= _MAX_MATCHES:
                        truncated = True
                        break
                if truncated:
                    break

            if total == 0:
                if hard_error is not None:
                    rc, stderr = hard_error
                    stderr = (stderr or "").strip() or "unknown error"
                    if len(stderr) > 500:
                        stderr = stderr[:500] + "..."
                    return ToolResult(content=f"Error: grep failed (exit {rc}): {stderr}")
                return ToolResult(content="No matches found")

            sections: list[str] = []
            if primary_lines:
                sections.append("\n".join(primary_lines))
            for root in secondary_reals:
                hits = secondary_lines.get(root)
                if hits:
                    label = labels.get(root, os.path.basename(root))
                    sections.append(f"[project: {label}]\n" + "\n".join(hits))

            body = "\n".join(sections)
            if truncated:
                body += f"\n[... truncated at {_MAX_MATCHES} matches, refine your pattern]"
            return ToolResult(content=body)

        except Exception as e:
            return ToolResult(content=f"Error: {str(e)}")

    @staticmethod
    def _owning_root(candidate: str, primary_real: str,
                     secondary_reals: list[str]) -> str | None:
        if candidate == primary_real or candidate.startswith(primary_real + os.sep):
            return primary_real
        for root in secondary_reals:
            if candidate == root or candidate.startswith(root + os.sep):
                return root
        return None

    def _jobs(self, search_dirs, primary_real, secondary_reals, memory_reals, glob_filter):
        """The rg runs for each search dir: ``(search_dir, owner, is_secondary,
        memory_ok, (targets, exclude_internal, named))``.

        A secondary root is walked with ``orbital/`` and ``.git/`` pruned; an
        in-scope project's memory files (2026-11-07) are then searched by
        name in further runs, so rg never walks the rest of ``orbital/``.
        rg ignores ``-g`` for files named on the command line, so the glob
        filter is applied to those names here."""
        for search_dir in search_dirs:
            owner = self._owning_root(search_dir, primary_real, secondary_reals)
            is_secondary = owner is not None and owner != primary_real
            memory_ok = is_secondary and owner in memory_reals
            if memory_ok and os.path.isfile(search_dir) and is_memory_file(search_dir, owner):
                yield search_dir, owner, is_secondary, memory_ok, ([search_dir], False, True)
                continue
            yield search_dir, owner, is_secondary, memory_ok, ([search_dir], is_secondary, False)
            if not memory_ok or not os.path.isdir(search_dir):
                continue
            base = os.path.realpath(search_dir)
            files = [
                path for path in memory_file_paths(owner)
                if path.startswith(base + os.sep) and os.path.isfile(path)
                and is_memory_file(os.path.realpath(path), owner)
                and (glob_filter is None or _glob_allows(path, base, glob_filter))
            ]
            for batch in _batches(files):
                yield search_dir, owner, is_secondary, memory_ok, (batch, False, True)

    @staticmethod
    def _run_rg(rg: str, targets, pattern: str, *, fixed: bool,
                glob_filter: str | None, exclude_internal: bool,
                with_filename: bool = False):
        """Run ripgrep over ``targets`` (one directory, or named files).
        Returns (returncode, stdout, stderr).

        ``returncode`` is None on timeout / exec failure (stderr carries the
        user-facing error). ``exclude_internal`` adds globs that keep a
        secondary project's ``orbital/`` and ``.git/`` out of the results.
        ``with_filename`` keeps the path on every line (rg drops it when it
        is given a single file).
        """
        if isinstance(targets, str):
            targets = [targets]
        cmd = [
            rg,
            "--line-number",
            "--no-heading",
            "--color", "never",
            "--max-count", str(_MAX_COUNT_PER_FILE),
            "--max-columns", str(_MAX_COLUMNS),
        ]
        if with_filename:
            cmd.append("--with-filename")
        if fixed:
            cmd.append("-F")
        if glob_filter:
            cmd.extend(["-g", glob_filter])
        if exclude_internal:
            cmd.extend(["-g", "!orbital", "-g", "!.git"])
        cmd.extend(["--", pattern, *targets])
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=_TIMEOUT_SECONDS,
                encoding="utf-8", errors="replace",
                creationflags=win_no_window_flags(),
            )
        except subprocess.TimeoutExpired:
            return None, "", f"Error: grep timed out after {_TIMEOUT_SECONDS}s"
        except FileNotFoundError:
            return None, "", "Error: ripgrep binary could not be executed"
        except Exception as e:
            return None, "", f"Error: failed to run grep: {str(e)}"
        return result.returncode, result.stdout or "", result.stderr or ""


def _batches(paths: list[str]):
    """``paths`` in order, cut so that each part fits on one command line."""
    batch: list[str] = []
    size = 0
    for path in paths:
        cost = len(path) + 3                   # two quotes and a space
        if batch and size + cost > _MAX_TARGET_CHARS:
            yield batch
            batch, size = [], 0
        batch.append(path)
        size += cost
    if batch:
        yield batch


def _glob_allows(path: str, base: str, glob: str) -> bool:
    """rg ``-g`` semantics, near enough, for a file named on the command
    line: a glob without ``/`` matches the basename, one with ``/`` the path
    relative to the search dir; a leading ``!`` excludes."""
    negate = glob.startswith("!")
    g = glob[1:] if negate else glob
    if "/" in g:
        target = os.path.relpath(path, base).replace(os.sep, "/")
        g = g.lstrip("/")
    else:
        target = os.path.basename(path)
    hit = fnmatch.fnmatch(target, g)
    return not hit if negate else hit


def _split_rg_line(line: str) -> tuple[str, str, str] | None:
    """Parse a ripgrep --no-heading line into (path, lineno, content).

    On Windows, paths contain 'C:\\...' — the drive colon is not a separator.
    Strategy: find the first ':<digits>:' boundary — that separates path from
    lineno from content.
    """
    if not line:
        return None
    # Find the position where :<digits>: appears
    i = 0
    n = len(line)
    while i < n:
        idx = line.find(":", i)
        if idx == -1:
            return None
        # Check that what follows is <digits>:
        j = idx + 1
        start = j
        while j < n and line[j].isdigit():
            j += 1
        if j > start and j < n and line[j] == ":":
            path = line[:idx]
            lineno = line[start:j]
            content = line[j + 1:]
            return (path, lineno, content)
        i = idx + 1
    return None
