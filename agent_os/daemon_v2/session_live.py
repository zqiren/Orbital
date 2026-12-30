# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""What a session needs, per list row (spec 222 §5, contract §9a).

Four facts every session-list entry and Workbench feed row carry, each from
something the daemon observes, never from reading reply text:

- ``needs_you``: a pending approval (Orbital's own, or a worker's permission /
  connector write), a worker question the USER answers, or an open
  ``ASKS.md`` ask the session opened. Read from the live pending structures
  at list time; never stored.
- ``plan``: the latest to-do list a worker in the session reported (kept in
  memory by the activity translator, cleared at its turn end).
- ``turn_started_at``: when the working turn began (in memory, per run).
- ``last_turn``: how the last ENDED turn ended (failed / limited), from the
  session's last turn-end row (the session index keeps it, so it survives a
  restart) and Orbital's in-memory terminal event; the limit is read from the
  quota store at list time.

Nothing here writes to disk.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

TEXT_MAX = 120
PLAN_ENTRIES_MAX = 20

# A turn's end, as one row of a session log records it.
OUTCOME_OK = "ok"
OUTCOME_FAILED = "failed"
OUTCOME_CANCELLED = "cancelled"

# ``_meta.kind`` of a worker's terminal row (lifecycle_observer).
_FAILED_TERMINALS = frozenset({"error", "failed"})
_CANCELLED_TERMINALS = frozenset({"stopped", "interrupted"})
# Orbital's own system rows that end a run. These are the daemon's fixed
# prefixes (loop.py writes them), not model text; the left-off reader keys
# on the same two.
_MANAGER_ERROR_PREFIX = "LLM error"
_MANAGER_CANCEL_PREFIX = "[cancelled by user]"
_BOOKKEEPING_KINDS = frozenset({"memory_record", "memory_tidy", "ask_card", "own_agent"})
_LIVE_STATUSES = frozenset({"running", "waiting", "queued"})


# --------------------------------------------------------------------------
# last_turn: the turn-end row
# --------------------------------------------------------------------------

def _calls_complete(tool_calls) -> bool:
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        if fn.get("name") == "mark_task_complete":
            return True
    return False


def turn_end_of(rec: dict) -> dict | None:
    """The turn end ``rec`` records, or None when it ends no turn.

    ``{"outcome": ok | failed | cancelled, "at": ts, "limit": bool,
    "handle": str | None, "account_id": str | None}``. ``limit`` is True only
    for a worker error whose row carries the structured ``reason:
    usage_limit`` (quota_store.note_turn_failure stamped it)."""
    if not isinstance(rec, dict) or rec.get("_kind") in _BOOKKEEPING_KINDS:
        return None
    role = rec.get("role")
    at = rec.get("timestamp") if isinstance(rec.get("timestamp"), str) else None
    meta = rec.get("_meta") if isinstance(rec.get("_meta"), dict) else {}
    outcome = None
    limit = False
    if role == "assistant":
        tool_calls = rec.get("tool_calls")
        if not tool_calls or _calls_complete(tool_calls):
            outcome = OUTCOME_OK
    elif role == "system":
        event = meta.get("event")
        if event == "sub_agent_terminal":
            kind = meta.get("kind")
            if kind == "completed":
                outcome = OUTCOME_OK
            elif kind == "continued":
                outcome = OUTCOME_FAILED if meta.get("cause") == "error" else OUTCOME_OK
            elif kind in _FAILED_TERMINALS:
                outcome = OUTCOME_FAILED
                limit = kind == "error" and meta.get("reason") == "usage_limit"
            elif kind in _CANCELLED_TERMINALS:
                outcome = OUTCOME_CANCELLED
        elif event in ("start_failed", "sub_agent_dispatch_failed"):
            outcome = OUTCOME_FAILED
        elif not event and rec.get("source") == "management":
            content = rec.get("content") if isinstance(rec.get("content"), str) else ""
            if content.startswith(_MANAGER_ERROR_PREFIX):
                outcome = OUTCOME_FAILED
            elif content.startswith(_MANAGER_CANCEL_PREFIX):
                outcome = OUTCOME_CANCELLED
    if outcome is None:
        return None
    handle = meta.get("handle")
    account = meta.get("account_id")
    return {
        "outcome": outcome,
        "at": at,
        "limit": limit,
        "handle": handle if isinstance(handle, str) and handle else None,
        "account_id": account if isinstance(account, str) and account else None,
    }


class TurnEndTracker:
    """Fold a session's rows (in order) into its last turn end. The handle
    of a worker error row that names none is the last worker the session
    addressed (a dispatch marker's ``_meta.handle``)."""

    __slots__ = ("last", "_handle")

    def __init__(self) -> None:
        self.last: dict | None = None
        self._handle: str | None = None

    def feed(self, rec: dict) -> None:
        if not isinstance(rec, dict):
            return
        end = turn_end_of(rec)
        if end is not None:
            if end["outcome"] == OUTCOME_FAILED and end["handle"] is None:
                end["handle"] = self._handle
            self.last = end
        meta = rec.get("_meta")
        handle = meta.get("handle") if isinstance(meta, dict) else None
        if isinstance(handle, str) and handle:
            self._handle = handle


def last_turn_end(records) -> dict | None:
    tracker = TurnEndTracker()
    for rec in records:
        tracker.feed(rec)
    return tracker.last


def _parse(ts) -> datetime | None:
    if not isinstance(ts, str) or not ts:
        return None
    try:
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def merge_manager_event(turn_end: dict | None, event: dict | None) -> dict | None:
    """Orbital's in-memory terminal event (``error`` / ``stopped``) counts
    as a turn end when it is newer than the row's: a loop that raised writes
    no row of its own."""
    if not isinstance(event, dict):
        return turn_end
    kind = event.get("type")
    if kind == "error":
        outcome = OUTCOME_FAILED
    elif kind == "stopped":
        outcome = OUTCOME_CANCELLED
    else:
        return turn_end
    at = _parse(event.get("timestamp"))
    if turn_end is not None:
        row_at = _parse(turn_end.get("at"))
        if at is None or (row_at is not None and row_at >= at):
            return turn_end
    return {"outcome": outcome, "at": event.get("timestamp"), "limit": False,
            "handle": None, "account_id": None}


def last_turn(turn_end: dict | None, *, working: bool, pinned_target=None,
              quota_store=None) -> dict | None:
    """The contract's ``last_turn`` from the session's last turn end.

    Null while the session works (a new turn hides the last one's ending),
    after a success and after a cancel. A usage-limit error is ``limited``
    while the quota store still holds that account limited (its reset only
    when known), and null once the store cleared it."""
    if working or not isinstance(turn_end, dict):
        return None
    if turn_end.get("outcome") != OUTCOME_FAILED:
        return None
    if not turn_end.get("limit"):
        return {"kind": "failed", "resets_at": None}
    handle = turn_end.get("handle") or (pinned_target if isinstance(pinned_target, str) else None)
    if not handle or quota_store is None:
        return None
    account = turn_end.get("account_id")
    key = f"{handle}@{account}" if account and account != "home" else handle
    try:
        snap = quota_store.get(key)
    except Exception:  # noqa: BLE001 — display data
        return None
    if not snap or not snap.get("limited"):
        return None
    resets = snap.get("resets_at")
    return {"kind": "limited", "resets_at": resets if isinstance(resets, str) and resets else None}


def workbench_stop(stop: dict | None, turn: dict | None) -> dict | None:
    """The feed row's ``stop`` (left-off reader) made to agree with
    ``last_turn`` on the usage limit: a limit is ``usage_limit`` only while
    ``last_turn`` says limited (with its reset); a limit the store has since
    cleared reads as a turn that did not finish."""
    limited = isinstance(turn, dict) and turn.get("kind") == "limited"
    if limited:
        return {"cause": "usage_limit", "resets_at": turn.get("resets_at")}
    if isinstance(stop, dict) and stop.get("cause") == "usage_limit":
        return {"cause": "interrupted", "resets_at": None}
    return stop


# --------------------------------------------------------------------------
# needs_you
# --------------------------------------------------------------------------

def one_line(text, limit: int = TEXT_MAX) -> str:
    line = " ".join(str(text or "").split())
    if len(line) > limit:
        line = line[:limit - 1].rstrip() + "…"
    return line


def approval_text(tool_name, tool_args) -> str:
    """What a permission card asks to run: the command, else the path or
    address it touches, else the tool's name."""
    args = tool_args if isinstance(tool_args, dict) else {}
    for key in ("command", "cmd", "file_path", "path", "notebook_path", "url", "pattern"):
        value = args.get(key)
        if isinstance(value, list):
            value = " ".join(str(v) for v in value)
        if isinstance(value, str) and value.strip():
            return one_line(value)
    return one_line(tool_name or "")


def question_text(tool_args) -> str:
    """A question card's words: its first question, else its prompt, else
    the form's title."""
    args = tool_args if isinstance(tool_args, dict) else {}
    form = args.get("form") if isinstance(args.get("form"), dict) else {}
    for field in form.get("fields") or []:
        if isinstance(field, dict):
            label = field.get("label") or field.get("question")
            if isinstance(label, str) and label.strip():
                return one_line(label)
    prompt = args.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return one_line(prompt)
    title = form.get("title")
    return one_line(title) if isinstance(title, str) else ""


def needs_from_card(card: dict | None, default_source: str) -> dict | None:
    """``needs_you`` from an approval card payload (the manager's pending
    approval or ``get_pending_sub_agent_approval``'s card)."""
    if not isinstance(card, dict):
        return None
    source = card.get("source") if isinstance(card.get("source"), str) and card.get("source") \
        else default_source
    if card.get("kind") == "question":
        return {"kind": "question", "text": question_text(card.get("tool_args")),
                "source": source}
    text = card.get("command") if isinstance(card.get("command"), str) and card.get("command") \
        else None
    return {"kind": "approval",
            "text": one_line(text) if text else approval_text(
                card.get("tool_name"), card.get("tool_args")),
            "source": source}


# ASKS.md per workspace, read only when a listed session opened an ask, and
# re-read only when the file changed: (path) -> (mtime_ns, size, {id: text}).
_asks_cache: dict[str, tuple[int, int, dict]] = {}
_asks_lock = threading.Lock()


def open_ask_texts(workspace: str) -> dict:
    """``{ask id: text}`` of the project's open asks. Blocking (one stat,
    and a read when the file changed)."""
    from agent_os.agent import asks
    from agent_os.agent.project_paths import ProjectPaths
    if not workspace:
        return {}
    orbital_dir = ProjectPaths(workspace).orbital_dir
    path = asks.asks_path(orbital_dir)
    try:
        st = os.stat(path)
    except OSError:
        return {}
    with _asks_lock:
        hit = _asks_cache.get(path)
    if hit is not None and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        return hit[2]
    try:
        texts = {a.id: a.text for a in asks.read_asks(orbital_dir) if a.is_open}
    except Exception:  # noqa: BLE001 — display data
        logger.warning("needs_you: ASKS.md unreadable in %s", workspace, exc_info=True)
        texts = {}
    with _asks_lock:
        if len(_asks_cache) > 256:
            _asks_cache.clear()
        _asks_cache[path] = (st.st_mtime_ns, st.st_size, texts)
    return texts


def attach_ask_needs(workspace: str, sessions: list[dict]) -> None:
    """Stamp ``_ask_need`` (the newest open ask the session opened) on rows
    that opened asks. Blocking: call off the event loop, with the list."""
    if not any(row.get("ask_ids") for row in sessions):
        return
    texts = open_ask_texts(workspace)
    if not texts:
        return
    for row in sessions:
        ids = [i for i in (row.get("ask_ids") or []) if isinstance(i, str) and i in texts]
        if ids:
            row["_ask_need"] = {
                "kind": "ask", "text": one_line(texts[ids[-1]]),
                "source": row.get("pinned_target") or "manager",
            }


def with_ask_needs(workspace: str, sessions: list[dict]) -> list[dict]:
    """``attach_ask_needs`` returning the list (for a ``to_thread`` lambda)."""
    try:
        attach_ask_needs(workspace, sessions)
    except Exception:  # noqa: BLE001 — display data
        logger.warning("needs_you: asks read failed for %s", workspace, exc_info=True)
    return sessions


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------

def plan_summary(entries) -> dict | None:
    """``{done, total, current, entries}`` of a to-do list (any agent's,
    already in plan-row vocabulary or not)."""
    from agent_os.agent.transports.plan_row import plan_status
    if not isinstance(entries, list):
        return None
    norm = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        content = e.get("content")
        if not isinstance(content, str):
            content = str(content or "")
        norm.append({"content": one_line(content, 200), "status": plan_status(e.get("status"))})
    if not norm:
        return None
    done = sum(1 for e in norm if e["status"] == "completed")
    current = next((e for e in norm if e["status"] == "in_progress"), None)
    current = current or next((e for e in norm if e["status"] == "pending"), None)
    return {"done": done, "total": len(norm),
            "current": current["content"] if current is not None else None,
            "entries": norm[:PLAN_ENTRIES_MAX]}


def plan_of_chunk(chunk_type, metadata) -> dict | None:
    """The plan a worker chunk reports, summarised, or None: a Plan row
    (``plan_row_event`` carries its entries as ``plan_entries``) or Claude
    Code's TodoWrite call (its ``todos``)."""
    meta = metadata if isinstance(metadata, dict) else {}
    entries = meta.get("plan_entries")
    if entries is None and chunk_type == "tool_activity" and meta.get("tool_name") == "TodoWrite":
        tool_input = meta.get("tool_input")
        entries = tool_input.get("todos") if isinstance(tool_input, dict) else None
    return plan_summary(entries) if isinstance(entries, list) else None


# --------------------------------------------------------------------------
# The one annotation both routes run (on the event loop)
# --------------------------------------------------------------------------

def _earliest(*values) -> str | None:
    best = None
    best_at = None
    for value in values:
        at = _parse(value)
        if at is not None and (best_at is None or at < best_at):
            best, best_at = value, at
    return best


def annotate(project_id: str, sessions: list[dict], *, agent_manager,
             sub_agent_manager, quota_store=None) -> list[dict]:
    """Add ``needs_you``, ``plan``, ``turn_started_at`` and ``last_turn`` to
    each row (rows already carry ``worker_running``). Runs on the event loop:
    it reads the live pending structures. Never raises; a failed read leaves
    that fact null."""
    worker_waits: dict = {}
    worker_starts: dict = {}
    plans: dict = {}
    try:
        if sub_agent_manager is not None:
            waits = getattr(sub_agent_manager, "user_waits", None)
            if callable(waits):
                worker_waits = waits(project_id) or {}
            starts = getattr(sub_agent_manager, "turn_starts", None)
            if callable(starts):
                worker_starts = starts(project_id) or {}
    except Exception:  # noqa: BLE001
        logger.warning("session live state: worker read failed", exc_info=True)
    translator = getattr(agent_manager, "_activity_translator", None)
    plan_for = getattr(translator, "plans_for", None)
    if callable(plan_for):
        try:
            plans = plan_for(project_id) or {}
        except Exception:  # noqa: BLE001
            plans = {}
    manager_starts = {}
    starts_of = getattr(agent_manager, "turn_starts", None)
    if callable(starts_of):
        try:
            manager_starts = starts_of(project_id) or {}
        except Exception:  # noqa: BLE001
            manager_starts = {}
    if quota_store is None:
        from agent_os.daemon_v2.quota_store import get_quota_store
        quota_store = get_quota_store()

    for row in sessions:
        sid = row.get("session_id")
        status = row.get("status")
        working = status in _LIVE_STATUSES or bool(row.get("worker_running"))
        ask_need = row.pop("_ask_need", None)
        turn_end = row.pop("_turn_end", None)
        needs = None
        if status == "pending_approval":
            try:
                card = agent_manager.get_pending_approval(project_id, session_id=sid)
            except Exception:  # noqa: BLE001
                card = None
            needs = needs_from_card(card, "manager") or {
                "kind": "approval", "text": "", "source": "manager"}
        if needs is None and sid in worker_waits:
            needs = needs_from_card(worker_waits[sid], "manager")
        if needs is None:
            needs = ask_need
        row["needs_you"] = needs
        row["plan"] = plans.get(sid) if working else None
        row["turn_started_at"] = (_earliest(manager_starts.get(sid), worker_starts.get(sid))
                                  if working else None)
        try:
            turn_end = merge_manager_event(turn_end, row.get("last_terminal_event"))
            row["last_turn"] = last_turn(turn_end, working=working,
                                         pinned_target=row.get("pinned_target"),
                                         quota_store=quota_store)
        except Exception:  # noqa: BLE001
            logger.warning("session live state: last_turn failed for %s", sid, exc_info=True)
            row["last_turn"] = None
    return sessions
