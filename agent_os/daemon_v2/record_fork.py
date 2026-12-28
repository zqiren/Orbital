# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 224 Part A: a pinned agent's end-of-turn record runs on a throwaway
fork of the agent's own session, never on the session itself.

What lives here (the transports do the agent-specific part):

- ``RecordStore``: one small JSON file under the daemon's data dir
  (``record_forks.json``). It holds the forks in use (written BEFORE a fork
  is used, removed once it is deleted; anything still listed at daemon start
  is deleted then) and, per (project, session, worker), the last turn whose
  record finished and whether that session fell back to the in-session
  record. Additive: an older Orbital never reads the file.
- ``record_span`` / ``boundary_line``: which turns the next record covers,
  and the line the record message carries about it (both send paths).
- ``memory_write_guard``: the files a fork may write.
- ``run_fork``: make the fork, run one hidden turn on it, delete it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

logger = logging.getLogger(__name__)

FILE_NAME = "record_forks.json"

#: How the record gets from the fork into the memory files. ``reply``: the
#: agent writes it in its reply and Orbital applies it, one model call
#: (``agent/record_reply.py``). ``tools``: the agent edits the files itself,
#: about four calls. The switch back is this one line.
RECORD_BY_REPLY = "reply"
RECORD_BY_TOOLS = "tools"
RECORD_VIA = RECORD_BY_REPLY

#: How long one fork's record turn may run before it counts as failed.
FORK_TURN_TIMEOUT_S = 600.0

#: The boundary line quotes this much of the turn's opening message.
PREVIEW_CHARS = 80

#: The memory record row's ``_kind`` (``loop.MEMORY_RECORD_KIND``); repeated
#: here so this module never imports the agent loop.
_MEMORY_RECORD_KIND = "memory_record"

_MARKER_RE = re.compile(r'^\[Sub-agent\] Message sent to [^:]*: "(.*)"\. Transcript: ', re.S)


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------


def session_key(project_id: str, session_id: str | None, handle: str) -> str:
    return f"{project_id}/{session_id or ''}/{handle}"


class RecordStore:
    """``<data_dir>/record_forks.json``. Every method is synchronous and
    small; callers run on the daemon's one event loop, so there is no
    concurrent writer. Never raises on a bad or missing file: it reads as
    empty and the next write replaces it."""

    def __init__(self, data_dir: str):
        self.path = os.path.join(data_dir, FILE_NAME)

    # -- file ------------------------------------------------------------

    def _read(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self, data: dict) -> None:
        folder = os.path.dirname(self.path) or "."
        try:
            os.makedirs(folder, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".record_forks.", dir=folder)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
        except OSError:
            logger.warning("record fork store: cannot write %s", self.path, exc_info=True)

    def _section(self, data: dict, name: str) -> dict:
        section = data.get(name)
        if not isinstance(section, dict):
            section = data[name] = {}
        return section

    # -- forks -----------------------------------------------------------

    def add_fork(self, fork_id: str, entry: dict) -> None:
        data = self._read()
        self._section(data, "forks")[fork_id] = {
            **entry, "created": datetime.now(timezone.utc).isoformat()}
        self._write(data)

    def remove_fork(self, fork_id: str) -> None:
        data = self._read()
        forks = self._section(data, "forks")
        if forks.pop(fork_id, None) is not None:
            self._write(data)

    def forks(self) -> dict[str, dict]:
        forks = self._read().get("forks")
        return {k: v for k, v in forks.items() if isinstance(v, dict)} if isinstance(forks, dict) else {}

    def sweep(self) -> list[str]:
        """Delete every fork still listed (a daemon that died mid-record) and
        drop its entry. Only the exact file an entry names is touched."""
        removed: list[str] = []
        for fork_id, entry in self.forks().items():
            try:
                delete_fork_files(entry)
            except Exception:  # noqa: BLE001 — a sweep never blocks a start
                logger.warning("record fork sweep: %s not deleted", fork_id, exc_info=True)
                continue
            self.remove_fork(fork_id)
            removed.append(fork_id)
        if removed:
            logger.info("record fork sweep: deleted %d leftover fork(s)", len(removed))
        return removed

    # -- per-session state -------------------------------------------------

    def session_state(self, key: str) -> dict:
        state = self._read().get("sessions")
        entry = state.get(key) if isinstance(state, dict) else None
        return dict(entry) if isinstance(entry, dict) else {}

    def _update_session(self, key: str, **fields) -> None:
        data = self._read()
        sessions = self._section(data, "sessions")
        entry = sessions.get(key) if isinstance(sessions.get(key), dict) else {}
        entry.update(fields)
        sessions[key] = entry
        self._write(data)

    def set_recorded(self, key: str, dispatch_id: str) -> None:
        self._update_session(key, recorded_through=dispatch_id,
                             recorded_at=datetime.now(timezone.utc).isoformat())

    def set_fork_off(self, key: str, reason: str) -> None:
        self._update_session(key, fork="off", fork_off_reason=reason[:300])

    def fork_off(self, key: str) -> bool:
        return self.session_state(key).get("fork") == "off"


_STORES: dict[str, RecordStore] = {}


def store_for(project_store) -> RecordStore | None:
    """The store under the daemon's data dir (the project store's), or None
    when there is no real one (tests with a mocked store)."""
    data_dir = getattr(project_store, "_data_dir", None)
    if not isinstance(data_dir, str) or not data_dir:
        return None
    key = os.path.abspath(data_dir)
    store = _STORES.get(key)
    if store is None:
        store = _STORES[key] = RecordStore(key)
    return store


def delete_fork_files(entry: dict) -> None:
    """Delete what a fork entry names: the session file (and Claude Code's
    sibling folder of the same id), or nothing when it names nothing (an
    ephemeral Codex fork leaves no file). A path whose file name does not
    carry the entry's own native id is refused."""
    path = entry.get("path")
    native = entry.get("native_id")
    if not isinstance(path, str) or not path:
        return
    if not isinstance(native, str) or not native or native not in os.path.basename(path):
        raise ValueError(f"fork entry path {path!r} does not name its id {native!r}")
    if not os.path.exists(path) and entry.get("agent") == "claude-code":
        # The CLI may name the project folder differently from our slug (a
        # long path): the id is a fresh uuid, so its file is found by name.
        import glob
        projects = os.path.dirname(os.path.dirname(path))
        found = sorted(glob.glob(os.path.join(glob.escape(projects), "*", f"{native}.jsonl")))
        if found:
            path = found[0]
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    if entry.get("agent") == "claude-code":
        sibling = os.path.join(os.path.dirname(path), native)
        if os.path.isdir(sibling):
            shutil.rmtree(sibling, ignore_errors=True)


# ---------------------------------------------------------------------------
# What the record covers
# ---------------------------------------------------------------------------


@dataclass
class RecordSpan:
    """The unrecorded turns a record covers, by their dispatch markers in the
    Orbital session: ``first`` opens the span, ``through`` is the last turn
    it covers, ``turns`` how many dispatches that is."""
    first_dispatch_id: str
    first_preview: str
    first_started_at: str | None
    through: str
    turns: int


def _marker_preview(row: dict) -> str:
    meta = row.get("_meta") if isinstance(row.get("_meta"), dict) else {}
    text = meta.get("display_content") or row.get("content") or ""
    m = _MARKER_RE.match(text) if isinstance(text, str) else None
    preview = m.group(1) if m else ""
    preview = " ".join(preview.split())
    if len(preview) > PREVIEW_CHARS:
        preview = preview[:PREVIEW_CHARS].rstrip() + "…"
    return preview


def dispatch_markers(rows, handle: str) -> list[tuple[int, dict]]:
    """``(position, row)`` of the session's dispatch markers to ``handle``
    (legacy markers without a handle count, as ``_worker_run_tool_rows``
    reads them)."""
    out = []
    for pos, row in enumerate(rows or []):
        meta = row.get("_meta") if isinstance(row, dict) else None
        if not isinstance(meta, dict) or not meta.get("dispatch_id"):
            continue
        if meta.get("handle") not in (None, handle):
            continue
        out.append((pos, row))
    return out


def last_turn_dispatch(rows, handle: str) -> str | None:
    """The newest dispatch to ``handle`` that is not a record turn."""
    for _pos, row in reversed(dispatch_markers(rows, handle)):
        if row.get("_kind") != _MEMORY_RECORD_KIND:
            return row["_meta"]["dispatch_id"]
    return None


def record_span(rows, handle: str, recorded_through: str | None,
                through: str | None = None) -> RecordSpan | None:
    """The turns since the last finished record, up to ``through`` (default:
    the newest turn). The last record is the later of: the turn
    ``recorded_through`` names (a fork's record, or a turn that wrote memory
    itself) and the newest in-session record turn's marker. None when there
    is no unrecorded turn to name."""
    markers = dispatch_markers(rows, handle)
    anchor = -1
    for pos, row in markers:
        dispatch_id = row["_meta"]["dispatch_id"]
        if row.get("_kind") == _MEMORY_RECORD_KIND or (
                recorded_through and dispatch_id == recorded_through):
            anchor = max(anchor, pos)
    span: list[dict] = []
    for pos, row in markers:
        if pos <= anchor or row.get("_kind") == _MEMORY_RECORD_KIND:
            continue
        span.append(row)
        if through and row["_meta"]["dispatch_id"] == through:
            break
    else:
        if through:
            # ``through`` is not after the last record: nothing unrecorded.
            return None
    if not span:
        return None
    first = span[0]
    return RecordSpan(
        first_dispatch_id=first["_meta"]["dispatch_id"],
        first_preview=_marker_preview(first),
        first_started_at=first.get("timestamp") if isinstance(first.get("timestamp"), str) else None,
        through=span[-1]["_meta"]["dispatch_id"],
        turns=len(span),
    )


def boundary_line(span: RecordSpan | None) -> str | None:
    """The record message's boundary line (spec 224 A2), or None."""
    if span is None or not span.first_preview:
        return None
    quoted = f'"{span.first_preview}"'
    if span.turns <= 1:
        return (f"This turn began with the user's message that starts: {quoted}. "
                "Everything before it is already recorded.")
    return (f"The turns since the user's message that starts: {quoted} are not "
            "recorded yet; record what is durable from all of them. Everything "
            "before that message is already recorded.")


# ---------------------------------------------------------------------------
# What a fork may write
# ---------------------------------------------------------------------------


def _real(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def memory_write_guard(workspace: str, handle: str, cwd: str | None = None
                       ) -> Callable[[str], bool]:
    """``allow(path) -> bool`` for a fork's writes: the project's memory
    files (with topics: any note file, and a new topic's ``_topic.md``), and in
    a project without topics the agent's own MEMORY.md, nothing else. A relative path is
    resolved against the fork's cwd (the session's worktree when it works in
    one, where a relative ``orbital/`` is the worktree's copy, not memory).
    Both sides go through realpath."""
    from agent_os.agent import topics
    from agent_os.agent.project_paths import ProjectPaths
    paths = ProjectPaths(workspace)
    allowed = {_real(p) for p in (
        paths.project_state, paths.decisions, paths.lessons, paths.index,
        os.path.join(paths.orbital_dir, "ASKS.md"), paths.project_goals,
    )}
    has_topics = topics.active(workspace)
    if has_topics:
        allowed.add(_real(paths.user_directives))
    else:
        allowed.add(_real(os.path.join(paths.sub_agent_dir(handle), "MEMORY.md")))
    base = cwd or workspace

    def allow(path) -> bool:
        if not isinstance(path, str) or not path.strip():
            return False
        raw = path.strip()
        full = raw if os.path.isabs(raw) else os.path.join(base, raw)
        name = topics.page_name_for_path(full, workspace) if has_topics else None
        if name is not None:
            file = name.partition("/")[2]          # of the names Orbital keeps, only the header
            return name == topics.TRAY or file == "_topic" or file[:1] not in ("", "_", ".")
        return _real(full) in allowed

    return allow


# ---------------------------------------------------------------------------
# Running one fork
# ---------------------------------------------------------------------------


@dataclass
class ForkOutcome:
    ok: bool
    detail: str = ""
    #: The agent's last reply on the fork.
    reply: str = ""
    #: The fork's model calls and tokens (``USAGE_KEYS``).
    usage: dict = field(default_factory=dict)


USAGE_KEYS = ("calls", "cache_read", "cache_write", "input", "output")


def add_usage(total: dict, more: dict | None) -> dict:
    """``more`` added into ``total`` (a fork's running count, or two forks)."""
    for key in USAGE_KEYS:
        total[key] = total.get(key, 0) + int((more or {}).get(key, 0) or 0)
    return total


def usage_text(usage: dict) -> str:
    return (f"{usage.get('calls', 0)} call(s), cache read {usage.get('cache_read', 0)}, "
            f"cache write {usage.get('cache_write', 0)}, input {usage.get('input', 0)}, "
            f"output {usage.get('output', 0)}")


async def run_fork(parent, text: str, *, store: RecordStore | None,
                   allow_write: Callable[[str], bool], env: dict | None = None,
                   dispatch_mcp: dict | None = None, cut: str | None = None,
                   timeout: float = FORK_TURN_TIMEOUT_S, refuse_tools: bool = False,
                   again: Callable[[str], str | None] | None = None,
                   on_write: Callable[[dict], None] | None = None) -> ForkOutcome:
    """Fork ``parent`` (a live worker transport whose ``can_fork_record`` is
    True) at its last finished turn, run ``text`` there as one turn, then
    stop and delete the fork. Never raises: the outcome says what happened.

    ``refuse_tools``: the fork answers in its reply, every tool call is
    refused. ``again(reply)`` may return one follow-up message, sent once on
    the same fork; the outcome carries the last reply.

    The fork is listed in ``store`` before anything of it exists on disk
    (its id is chosen here) and unlisted only once it is deleted."""
    fork_id = str(uuid.uuid4())
    fork = None
    listed = False
    try:
        spec = getattr(parent, "start_spec", None)
        if not spec:
            return ForkOutcome(False, "the worker's start arguments are unknown")
        fork = parent.record_fork(fork_id=fork_id, allow_write=allow_write,
                                  dispatch_mcp=dispatch_mcp, cut=cut,
                                  **({"refuse_tools": True} if refuse_tools else {}))
        fork.on_record_write = on_write
        entry = fork.record_fork_entry()
        if store is not None:
            store.add_fork(fork_id, entry)
            listed = True
        command, args, workspace, start_env = spec
        await asyncio.wait_for(
            fork.start(command, list(args or []), workspace,
                       env if env is not None else start_env),
            timeout)
        if store is not None:
            # A Codex fork knows its own file only once it is open (none for
            # an ephemeral one).
            store.add_fork(fork_id, fork.record_fork_entry())
        asked_again = False
        while True:
            cause = await asyncio.wait_for(fork.run_record_turn(text), timeout)
            reply = str(getattr(fork, "record_reply", "") or "")
            usage = add_usage({}, getattr(fork, "record_usage", None))
            logger.info("record fork %s ended %s (%s so far): %s", fork_id, cause,
                        usage_text(usage), " ".join(reply.split())[:200])
            if cause != "success":
                return ForkOutcome(False, f"the fork's turn ended {cause}", reply, usage)
            more = again(reply) if again is not None and not asked_again else None
            if not more:
                return ForkOutcome(True, "", reply, usage)
            asked_again, text = True, more
    except asyncio.TimeoutError:
        return ForkOutcome(False, "the fork's turn timed out")
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 — a record never breaks anything
        logger.debug("record fork failed", exc_info=True)
        return ForkOutcome(False, f"{type(exc).__name__}: {exc}"[:300])
    finally:
        if fork is not None:
            try:
                await asyncio.wait_for(fork.stop(), 30.0)
            except BaseException:  # noqa: BLE001 — cleanup continues
                logger.warning("record fork %s did not stop cleanly", fork_id, exc_info=True)
            try:
                delete_fork_files(fork.record_fork_entry())
                if listed:
                    store.remove_fork(fork_id)
            except Exception:  # noqa: BLE001 — the start sweep retries it
                logger.warning("record fork %s not deleted; the next start will",
                               fork_id, exc_info=True)
