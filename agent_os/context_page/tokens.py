# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tokens per session, as recorded, for the project context page.

Two sources, nothing estimated (a session with no record has no figure,
``None``, never zero):

* **Orbital's own ledger** (``orbital/ledger/usage.jsonl``, written by the
  manager loop and the Claude Code / Codex transports): one line per model
  reply, the four disjoint token fields summed. It is append-only, so it is
  read incrementally from where the last read stopped.
* **A native transcript** of a session imported from another agent's
  history (not run in Orbital): Claude Code's and Codex's own usage records.
  The readers below are copied from the Orbit plugin
  (``src/orbital_plugin/core/agents/claude_code.py`` and ``codex.py``, the
  token sections; same owner, GPL-3.0-or-later): every reply's usage
  counted once, re-reads of cached context included, the way the plugin's
  dashboard counts. Other agents have no token reader here: no figure.

Read-only. The caches live in this process's memory only.
"""

from __future__ import annotations

import json
import logging
import os
import threading

logger = logging.getLogger(__name__)

# The ledger's four disjoint token fields (budget/normalize.py).
LEDGER_FIELDS = ("uncached_input", "cache_read", "cache_write", "output")
# Ledger source -> the agent it belongs to.
LEDGER_AGENT = {"management": "orbital", "subagent:claude-code": "claude-code",
                "subagent:codex": "codex"}
# The agents with a native token reader.
NATIVE_READERS = ("claude-code", "codex")


def _int(v) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def ledger_agent(source: str | None) -> str | None:
    if not isinstance(source, str):
        return None
    if source in LEDGER_AGENT:
        return LEDGER_AGENT[source]
    if source.startswith("subagent:"):
        return source[len("subagent:"):] or None
    return None


# --------------------------------------------------------------------------
# Orbital's ledger, read incrementally
# --------------------------------------------------------------------------


class _LedgerState:
    __slots__ = ("ino", "offset", "by_session", "agents")

    def __init__(self):
        self.ino = None
        self.offset = 0
        # session id -> agent -> tokens
        self.by_session: dict[str, dict[str, int]] = {}
        self.agents: set[str] = set()


_ledgers: dict[str, _LedgerState] = {}
_ledger_lock = threading.Lock()


def read_ledger(path: str) -> dict[str, dict[str, int]]:
    """``{session_id: {agent: tokens}}`` from one project's ledger. Reads
    only the bytes appended since the last call; a file that shrank or was
    replaced is read again from the start."""
    with _ledger_lock:
        state = _ledgers.get(path)
        try:
            st = os.stat(path)
        except OSError:
            _ledgers.pop(path, None)
            return {}
        if state is None or state.ino != st.st_ino or st.st_size < state.offset:
            state = _LedgerState()
            state.ino = st.st_ino
            _ledgers[path] = state
        if st.st_size > state.offset:
            try:
                with open(path, "rb") as fh:
                    fh.seek(state.offset)
                    chunk = fh.read(st.st_size - state.offset)
            except OSError:
                return {k: dict(v) for k, v in state.by_session.items()}
            # Only whole lines: a line being appended right now waits for
            # the next read.
            end = chunk.rfind(b"\n")
            if end >= 0:
                for raw in chunk[:end].splitlines():
                    _ledger_line(state, raw)
                state.offset += end + 1
        return {k: dict(v) for k, v in state.by_session.items()}


def _ledger_line(state: _LedgerState, raw: bytes) -> None:
    try:
        rec = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return
    if not isinstance(rec, dict):
        return
    sid = rec.get("session_id")
    agent = ledger_agent(rec.get("source"))
    if not isinstance(sid, str) or not sid or agent is None:
        return
    n = sum(_int(rec.get(k)) for k in LEDGER_FIELDS)
    per = state.by_session.setdefault(sid, {})
    per[agent] = per.get(agent, 0) + n


# --------------------------------------------------------------------------
# Native transcripts: the plugin's readers (copied), cached per file
# --------------------------------------------------------------------------

# Claude Code's usage fields (plugin claude_code.py ``_TOKEN_FIELDS``).
_CLAUDE_FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                  "output_tokens")


def _claude_reply(line: str):
    """``(record, message, usage)`` of a line that is a reply with usage, else None."""
    if '"usage"' not in line or '"assistant"' not in line:
        return None
    try:
        rec = json.loads(line)
    except ValueError:
        return None
    if not isinstance(rec, dict) or rec.get("type") != "assistant":
        return None
    msg = rec.get("message")
    usage = msg.get("usage") if isinstance(msg, dict) else None
    if not isinstance(usage, dict):
        return None
    return rec, msg, usage


def read_claude(path: str) -> dict:
    """One Claude Code file: ``{"ids": {message id: tokens}, "first_at"}``."""
    from agent_os.onboarding.sources._common import open_text
    ids: dict[str, int] = {}
    first_at = None
    n = 0
    with open_text(path) as fh:
        for line in fh:
            n += 1
            got = _claude_reply(line)
            if got is None:
                continue
            rec, msg, usage = got
            tokens = sum(_int(usage.get(k)) for k in _CLAUDE_FIELDS)
            key = msg.get("id") or rec.get("requestId") or f"line:{n}"
            if not isinstance(key, str):
                key = f"line:{n}"
            if tokens > ids.get(key, -1):
                ids[key] = tokens
            if first_at is None and isinstance(rec.get("timestamp"), str):
                first_at = rec["timestamp"]
    return {"ids": ids, "first_at": first_at}


def rollup_claude(files: dict[str, dict]) -> dict[str, int | None]:
    """Session path -> tokens: each reply once, in the file that has it
    first (resumed and forked sessions copy replies); sub-agents' files
    (``parent`` set) added to their session."""
    claude = [(e.get("first_at") or "~", p, e) for p, e in files.items()]
    claude.sort(key=lambda x: (x[0], x[1]))
    seen: set[str] = set()
    own: dict[str, int | None] = {}
    for _at, path, e in claude:
        ids = e.get("ids") or {}
        n = 0
        for key, tokens in ids.items():
            if key in seen:
                continue
            seen.add(key)
            n += tokens
        own[path] = n if ids else None
    out: dict[str, int | None] = {}
    for _at, path, e in claude:
        if not e.get("parent"):
            out[path] = own[path]
    for _at, path, e in claude:
        parent = e.get("parent")
        if parent and parent in out and own[path] is not None:
            out[parent] = (out.get(parent) or 0) + own[path]
    return out


def claude_folder_files(folder: str) -> list[tuple[str, str | None]]:
    """``(path, parent session path)`` for one Claude Code project folder:
    its sessions and their sub-agents' files (plugin ``claude_files``, for
    one folder)."""
    out: list[tuple[str, str | None]] = []
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return out
    for e in entries:
        try:
            if e.name.endswith(".jsonl") and e.is_file():
                out.append((e.path, None))
            elif e.is_dir():
                sub = os.path.join(e.path, "subagents")
                parent = e.path + ".jsonl"
                try:
                    subs = list(os.scandir(sub))
                except OSError:
                    continue
                for f in subs:
                    if f.name.endswith(".jsonl") and f.is_file():
                        out.append((f.path, parent))
        except OSError:
            continue
    return out


def read_codex(path: str) -> dict:
    """One rollout: ``{"tokens", "has_usage"}`` (plugin ``read_codex``; the
    thread/parent fields that roll sub-agent threads up are not used here)."""
    from agent_os.onboarding.sources._common import open_text
    responses: dict[str, int] = {}
    counted = 0             # token_count lines, before any token_usage_record
    has_usage = False
    seen_record = False
    prev_total = None
    thread = None
    start = None            # subagent_history_start_ordinal
    with open_text(path) as fh:
        for line in fh:
            if not ('"session_meta"' in line or '"token_usage_record"' in line
                    or '"token_count"' in line):
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            rtype = rec.get("type")
            payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
            if rtype == "session_meta":
                if thread is None:
                    thread = payload.get("id") if isinstance(payload.get("id"), str) else ""
                    s = payload.get("subagent_history_start_ordinal")
                    start = s if isinstance(s, int) else None
                continue
            ordinal = rec.get("ordinal")
            if start is not None and isinstance(ordinal, int) and ordinal < start:
                continue    # the parent's history, copied
            if rtype == "token_usage_record":
                if thread and payload.get("thread_id") not in (None, thread):
                    continue
                usage = payload.get("usage")
                if not isinstance(usage, dict):
                    continue
                seen_record = has_usage = True
                rid = payload.get("response_id")
                key = rid if isinstance(rid, str) and rid else f"ord:{ordinal}"
                responses[key] = max(responses.get(key, 0), _int(usage.get("total_tokens")))
            elif rtype == "event_msg" and payload.get("type") == "token_count" and not seen_record:
                info = payload.get("info")
                if not isinstance(info, dict):
                    continue
                total = (info.get("total_token_usage") or {}).get("total_tokens")
                last = (info.get("last_token_usage") or {}).get("total_tokens")
                has_usage = True
                if total != prev_total:
                    counted += _int(last)
                prev_total = total
    return {"tokens": counted + sum(responses.values()), "has_usage": has_usage}


_files: dict[str, tuple[tuple[int, int], dict]] = {}
_files_lock = threading.Lock()
_FILES_MAX = 20000


def _cached(path: str, reader) -> dict | None:
    """``reader(path)``, cached by the file's modification time and size."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    sig = (st.st_mtime_ns, st.st_size)
    with _files_lock:
        hit = _files.get(path)
    if hit is not None and hit[0] == sig:
        return hit[1]
    try:
        data = reader(path)
    except Exception:
        logger.warning("context page: could not read tokens of %s", path, exc_info=True)
        data = {}
    with _files_lock:
        if len(_files) >= _FILES_MAX:
            _files.clear()
        _files[path] = (sig, data)
    return data


def native_tokens(items) -> dict[str, int | None]:
    """``{path: tokens or None}`` for native sessions given as ``(agent,
    path)`` pairs: None for an agent with no reader, a missing file, or a
    transcript with no usage in it. Claude Code is rolled up per folder (the
    session's whole folder, so a reply a resumed or forked session copied
    counts once, in the file that has it first), once per folder."""
    out: dict[str, int | None] = {}
    claude_folders: dict[str, list[str]] = {}
    for agent, path in items:
        if not path:
            continue
        if agent == "codex":
            data = _cached(path, read_codex)
            out[path] = int(data.get("tokens") or 0) if data and data.get("has_usage") else None
        elif agent == "claude-code":
            claude_folders.setdefault(os.path.dirname(path), []).append(path)
        else:
            out[path] = None
    for folder, paths in claude_folders.items():
        files: dict[str, dict] = {}
        for fpath, parent in claude_folder_files(folder):
            data = _cached(fpath, read_claude)
            if data is None:
                continue
            files[fpath] = {**data, "parent": parent}
        rolled = rollup_claude(files)
        for path in paths:
            out[path] = rolled.get(path)
    return out
