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

Each source also gives a **fresh** figure for the same rows: the tokens
without the cached re-reads of context (the ledger's ``uncached_input +
cache_write + output``; a Claude Code reply's ``input_tokens +
cache_creation_input_tokens + output_tokens``; a Codex usage object's
``total_tokens - cached_input_tokens``, never negative). The same rows are
kept and de-duplicated exactly as for the totals, so a fresh figure is never
above its total. The page's headline counts these (``page.build``).

Each source also says **which day** its tokens were spent, the local
calendar day of the row's own timestamp (``local_day``): the ledger line's
``ts``, a Claude Code reply's ``timestamp``, a Codex usage line's
``timestamp``. A row with no readable time is kept under the day ``None``;
the page puts it on its session's last-activity day (``page.build``).

Read-only. The caches live in this process's memory only.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, tzinfo

logger = logging.getLogger(__name__)

# The ledger's four disjoint token fields (budget/normalize.py).
LEDGER_FIELDS = ("uncached_input", "cache_read", "cache_write", "output")
# The same without the cached re-reads: the fresh figure.
LEDGER_FRESH_FIELDS = ("uncached_input", "cache_write", "output")
# Ledger source -> the agent it belongs to.
LEDGER_AGENT = {"management": "orbital", "subagent:claude-code": "claude-code",
                "subagent:codex": "codex"}
# The agents with a native token reader.
NATIVE_READERS = ("claude-code", "codex")


# The zone "local day" is read in: None = this machine's (tests fix it).
LOCAL_TZ: tzinfo | None = None


def local_day(ts) -> str | None:
    """``YYYY-MM-DD``: the local calendar day of an ISO timestamp, or None.
    A timestamp with no zone is taken as local wall time already."""
    if not isinstance(ts, str) or len(ts) < 10:
        return None
    try:
        dt = datetime.fromisoformat(ts[:-1] + "+00:00" if ts.endswith("Z") else ts)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(LOCAL_TZ) if LOCAL_TZ is not None else dt.astimezone()
    return dt.date().isoformat()


def today() -> str:
    """Today's local date, ``YYYY-MM-DD``."""
    return datetime.now(LOCAL_TZ).date().isoformat()


def _add(days: dict, day, n: int) -> None:
    if n:
        days[day] = days.get(day, 0) + n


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
    __slots__ = ("ino", "offset", "by_session", "by_day", "by_session_fresh", "by_day_fresh", "agents")

    def __init__(self):
        self.ino = None
        self.offset = 0
        # session id -> agent -> tokens
        self.by_session: dict[str, dict[str, int]] = {}
        # session id -> agent -> local day (None: no time) -> tokens
        self.by_day: dict[str, dict[str, dict[str | None, int]]] = {}
        # the same rows, fresh tokens (cache reads left out)
        self.by_session_fresh: dict[str, dict[str, int]] = {}
        self.by_day_fresh: dict[str, dict[str, dict[str | None, int]]] = {}
        self.agents: set[str] = set()


_ledgers: dict[str, _LedgerState] = {}
_ledger_lock = threading.Lock()


def read_ledger(path: str) -> dict[str, dict[str, int]]:
    """``{session_id: {agent: tokens}}`` from one project's ledger. Reads
    only the bytes appended since the last call; a file that shrank or was
    replaced is read again from the start."""
    state = _read_ledger(path)
    if state is None:
        return {}
    with _ledger_lock:
        return {k: dict(v) for k, v in state.by_session.items()}


def read_ledger_days(path: str) -> dict[str, dict[str, dict[str | None, int]]]:
    """``{session_id: {agent: {local day or None: tokens}}}``: the same rows
    as ``read_ledger``, by the day of each row's ``ts``."""
    state = _read_ledger(path)
    if state is None:
        return {}
    with _ledger_lock:
        return {k: {g: dict(d) for g, d in v.items()} for k, v in state.by_day.items()}


def read_ledger_fresh(path: str) -> dict[str, dict[str, int]]:
    """``read_ledger``'s rows, each without its cached re-reads
    (``LEDGER_FRESH_FIELDS``)."""
    state = _read_ledger(path)
    if state is None:
        return {}
    with _ledger_lock:
        return {k: dict(v) for k, v in state.by_session_fresh.items()}


def read_ledger_fresh_days(path: str) -> dict[str, dict[str, dict[str | None, int]]]:
    """``read_ledger_days``'s rows, fresh tokens."""
    state = _read_ledger(path)
    if state is None:
        return {}
    with _ledger_lock:
        return {k: {g: dict(d) for g, d in v.items()} for k, v in state.by_day_fresh.items()}


def _read_ledger(path: str) -> _LedgerState | None:
    with _ledger_lock:
        state = _ledgers.get(path)
        try:
            st = os.stat(path)
        except OSError:
            _ledgers.pop(path, None)
            return None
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
                return state
            # Only whole lines: a line being appended right now waits for
            # the next read.
            end = chunk.rfind(b"\n")
            if end >= 0:
                for raw in chunk[:end].splitlines():
                    _ledger_line(state, raw)
                state.offset += end + 1
        return state


def _ledger_line(state: _LedgerState, raw: bytes) -> None:
    try:
        rec = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return
    if not isinstance(rec, dict):
        return
    sid = rec.get("session_id")
    agent = ledger_agent(rec.get("source"))
    if agent is None:
        return
    # A row with no session (a worker turn before its thread had an id) is
    # still the project's spend: kept under "", no session's.
    sid = sid if isinstance(sid, str) else ""
    n = sum(_int(rec.get(k)) for k in LEDGER_FIELDS)
    fresh = sum(_int(rec.get(k)) for k in LEDGER_FRESH_FIELDS)
    day = local_day(rec.get("ts"))
    per = state.by_session.setdefault(sid, {})
    per[agent] = per.get(agent, 0) + n
    _add(state.by_day.setdefault(sid, {}).setdefault(agent, {}), day, n)
    per = state.by_session_fresh.setdefault(sid, {})
    per[agent] = per.get(agent, 0) + fresh
    _add(state.by_day_fresh.setdefault(sid, {}).setdefault(agent, {}), day, fresh)


# --------------------------------------------------------------------------
# Native transcripts: the plugin's readers (copied), cached per file
# --------------------------------------------------------------------------

# Claude Code's usage fields (plugin claude_code.py ``_TOKEN_FIELDS``).
_CLAUDE_FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                  "output_tokens")
# The same without the cached re-reads.
_CLAUDE_FRESH_FIELDS = ("input_tokens", "cache_creation_input_tokens", "output_tokens")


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
    """One Claude Code file: ``{"ids": {message id: tokens}, "days": {message
    id: local day of the reply}, "fresh": {message id: fresh tokens of the
    same kept reply}, "first_at"}``."""
    from agent_os.onboarding.sources._common import open_text
    ids: dict[str, int] = {}
    fresh: dict[str, int] = {}
    days: dict[str, str | None] = {}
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
                fresh[key] = sum(_int(usage.get(k)) for k in _CLAUDE_FRESH_FIELDS)
                days[key] = local_day(rec.get("timestamp"))
            if first_at is None and isinstance(rec.get("timestamp"), str):
                first_at = rec["timestamp"]
    return {"ids": ids, "days": days, "fresh": fresh, "first_at": first_at}


def rollup_claude(files: dict[str, dict]) -> dict[str, int | None]:
    """Session path -> tokens: each reply once, in the file that has it
    first (resumed and forked sessions copy replies); sub-agents' files
    (``parent`` set) added to their session."""
    return rollup_claude_usage(files)[0]


def rollup_claude_usage(files: dict[str, dict]) -> tuple[dict[str, int | None], dict[str, dict]]:
    """``rollup_claude``, and each session's tokens by local day (each reply
    on the day it was written; the same replies, so the days sum to it)."""
    return rollup_claude_all(files)[:2]


def rollup_claude_all(files: dict[str, dict]) -> tuple[dict, dict, dict, dict]:
    """``rollup_claude_usage``, and the same replies' fresh tokens: ``(tokens,
    days, fresh, fresh_days)``, each ``{session path: …}``; ``fresh`` is None
    exactly where ``tokens`` is."""
    claude = [(e.get("first_at") or "~", p, e) for p, e in files.items()]
    claude.sort(key=lambda x: (x[0], x[1]))
    seen: set[str] = set()
    own: dict[str, int | None] = {}
    own_days: dict[str, dict] = {}
    own_fresh: dict[str, int] = {}
    own_fresh_days: dict[str, dict] = {}
    for _at, path, e in claude:
        ids = e.get("ids") or {}
        day_of = e.get("days") or {}
        fresh_of = e.get("fresh") or {}
        n = f = 0
        d: dict = {}
        fd: dict = {}
        for key, tokens in ids.items():
            if key in seen:
                continue
            seen.add(key)
            n += tokens
            _add(d, day_of.get(key), tokens)
            k = min(_int(fresh_of.get(key)), tokens)
            f += k
            _add(fd, day_of.get(key), k)
        own[path] = n if ids else None
        own_days[path] = d
        own_fresh[path] = f
        own_fresh_days[path] = fd
    out: dict[str, int | None] = {}
    out_days: dict[str, dict] = {}
    out_fresh: dict[str, int | None] = {}
    out_fresh_days: dict[str, dict] = {}
    for _at, path, e in claude:
        if not e.get("parent"):
            out[path] = own[path]
            out_days[path] = dict(own_days[path])
            out_fresh[path] = own_fresh[path] if own[path] is not None else None
            out_fresh_days[path] = dict(own_fresh_days[path])
    for _at, path, e in claude:
        parent = e.get("parent")
        if parent and parent in out and own[path] is not None:
            out[parent] = (out.get(parent) or 0) + own[path]
            out_fresh[parent] = (out_fresh.get(parent) or 0) + own_fresh[path]
            for day, n in own_days[path].items():
                _add(out_days[parent], day, n)
            for day, n in own_fresh_days[path].items():
                _add(out_fresh_days[parent], day, n)
    return out, out_days, out_fresh, out_fresh_days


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
    """One rollout: ``{"tokens", "has_usage", "days"}`` (plugin
    ``read_codex``; the thread/parent fields that roll sub-agent threads up
    are not used here). ``days``: the same tokens by the local day of the
    usage line that carries them. ``fresh`` / ``fresh_days``: the same usage
    objects' ``total_tokens - cached_input_tokens`` (never negative; no
    cached field counts 0), kept and counted exactly as the totals are."""
    from agent_os.onboarding.sources._common import open_text
    responses: dict[str, int] = {}
    responses_fresh: dict[str, int] = {}
    response_day: dict[str, str | None] = {}
    counted = 0             # token_count lines, before any token_usage_record
    counted_days: dict = {}
    counted_fresh = 0
    counted_fresh_days: dict = {}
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
                n = _int(usage.get("total_tokens"))
                if key not in responses or n > responses[key]:
                    responses[key] = n
                    responses_fresh[key] = _codex_fresh(usage)
                    response_day[key] = local_day(rec.get("timestamp"))
            elif rtype == "event_msg" and payload.get("type") == "token_count" and not seen_record:
                info = payload.get("info")
                if not isinstance(info, dict):
                    continue
                total = (info.get("total_token_usage") or {}).get("total_tokens")
                last_usage = info.get("last_token_usage") or {}
                last = last_usage.get("total_tokens")
                has_usage = True
                if total != prev_total:
                    day = local_day(rec.get("timestamp"))
                    counted += _int(last)
                    _add(counted_days, day, _int(last))
                    k = _codex_fresh(last_usage)
                    counted_fresh += k
                    _add(counted_fresh_days, day, k)
                prev_total = total
    days = dict(counted_days)
    for key, n in responses.items():
        _add(days, response_day.get(key), n)
    fresh_days = dict(counted_fresh_days)
    for key, n in responses_fresh.items():
        _add(fresh_days, response_day.get(key), n)
    return {"tokens": counted + sum(responses.values()), "has_usage": has_usage, "days": days,
            "fresh": counted_fresh + sum(responses_fresh.values()), "fresh_days": fresh_days}


def _codex_fresh(usage) -> int:
    """One Codex usage object without its cached input: ``total_tokens -
    cached_input_tokens``, never negative."""
    if not isinstance(usage, dict):
        return 0
    return max(0, _int(usage.get("total_tokens")) - _int(usage.get("cached_input_tokens")))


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
    return native_usage(items)[0]


def native_usage(items) -> tuple[dict[str, int | None], dict[str, dict]]:
    """``native_tokens``, and ``{path: {local day or None: tokens}}`` (the
    same tokens by the day of each reply; empty where there is no figure)."""
    return native_usage_all(items)[:2]


def native_usage_all(items) -> tuple[dict, dict, dict, dict]:
    """``native_usage``, and the same replies' fresh tokens: ``(tokens, days,
    fresh, fresh_days)``, each ``{path: …}``. ``fresh`` is None exactly where
    ``tokens`` is; ``fresh_days`` is empty there."""
    out: dict[str, int | None] = {}
    out_days: dict[str, dict] = {}
    out_fresh: dict[str, int | None] = {}
    out_fresh_days: dict[str, dict] = {}
    claude_folders: dict[str, list[str]] = {}
    for agent, path in items:
        if not path:
            continue
        if agent == "codex":
            data = _cached(path, read_codex)
            has = bool(data and data.get("has_usage"))
            out[path] = int(data.get("tokens") or 0) if has else None
            out_days[path] = dict(data.get("days") or {}) if has else {}
            out_fresh[path] = int(data.get("fresh") or 0) if has else None
            out_fresh_days[path] = dict(data.get("fresh_days") or {}) if has else {}
        elif agent == "claude-code":
            claude_folders.setdefault(os.path.dirname(path), []).append(path)
        else:
            out[path] = out_fresh[path] = None
            out_days[path] = {}
            out_fresh_days[path] = {}
    for folder, paths in claude_folders.items():
        files: dict[str, dict] = {}
        for fpath, parent in claude_folder_files(folder):
            data = _cached(fpath, read_claude)
            if data is None:
                continue
            files[fpath] = {**data, "parent": parent}
        rolled, rolled_days, rolled_fresh, rolled_fresh_days = rollup_claude_all(files)
        for path in paths:
            out[path] = rolled.get(path)
            out_days[path] = rolled_days.get(path) or {}
            out_fresh[path] = rolled_fresh.get(path) if out[path] is not None else None
            out_fresh_days[path] = (rolled_fresh_days.get(path) or {}) if out[path] is not None else {}
    return out, out_days, out_fresh, out_fresh_days
