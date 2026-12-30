# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Rebuildable per-project index of the session list (spec 066 phase 2).

The session JSONL files stay the file of record. This index only remembers,
for each file, the row the session list derives from it, keyed by the file's
mtime and size, so drawing the list does not open and parse every session log
again after each daemon restart (the in-memory cache it complements is cold on
every start). It lives next to the logs:

    {workspace}/orbital/sessions/.session-index.sqlite

and is disposable by design: delete it, or let it get corrupted, and the next
start rebuilds it from the files and produces the identical list. A row whose
file changed is re-derived from the file and written through. Nothing about a
session is stored ONLY here.

``derive_disk_entry`` is the single derivation of a list row from a log file;
the pre-index scan and the index build both call it, which is what makes the
two paths produce byte-identical lists.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import sqlite3
import threading

logger = logging.getLogger(__name__)

INDEX_FILENAME = ".session-index.sqlite"

# Bump whenever ``derive_disk_entry``'s output changes (a new field, a new
# naming rule): an index written under another version is emptied and rebuilt
# from the files, so it can never serve rows in an old shape.
#   "2": ``last_user_at`` / ``last_reply_at`` (spec 108).
#   "3": ``imported_from`` / ``imported`` on imported sessions (session
#        import, 2026-10-21).
#   "4": ``last_user_at`` skips bookkeeping rows; ``ask_ids`` (spec 154 §5.3).
#   "5": ``routed_by`` — "Orbital chose this project" (spec 180).
#   "6": a pin to a retired slug reads as its successor (spec 193).
#   "7": ``worktree`` on a session that works in a git worktree (2026-12-03).
#   "8": ``_turn_end`` — how the last ended turn ended (spec 222 §5.4).
#   "9": ``first_reply_at`` — the first reply after the user's last message
#        (spec 228 step 1); an autonomy note is no longer a reply.
#   "10": ``supervisor`` on a session in supervisor mode; names without its line.
INDEX_VERSION = "10"

# ``_kind`` tags of daemon bookkeeping rows (spec 112 A6, 124, 146). Some are
# ``role: "user"`` (the record turn's [MEMORY] ask), but none is the user's
# own message: they never set ``last_user_at`` and are never replies.
BOOKKEEPING_KINDS = frozenset({"memory_record", "memory_tidy", "ask_card", "own_agent"})


def is_user_row(rec: dict) -> bool:
    """The user's own message: a ``user`` row that is not bookkeeping
    (spec 154 §3: the record turn's ``user`` row landed after the reply and
    hid every finished worker task from the unread badge)."""
    return rec.get("role") == "user" and rec.get("_kind") not in BOOKKEEPING_KINDS


def ask_card_id(rec: dict) -> str | None:
    """The ask id an ``ask_card`` row records (spec 146), else None."""
    if rec.get("_kind") != "ask_card":
        return None
    meta = rec.get("_meta")
    ask_id = meta.get("ask_id") if isinstance(meta, dict) else None
    return ask_id if isinstance(ask_id, str) and ask_id else None

# ``_meta.event`` values of the system rows that answer the user (spec 108):
# a worker's terminal marker (completed / error / failed / stopped /
# interrupted / queue_dropped, lifecycle_observer) and a worker asking a
# question (``interaction_required`` — the user has to act). The dispatch ack
# ("Message sent to …") and "… started" rows carry no ``event`` and are not
# replies. Keep in step with ``lifecycle_observer.py``.
# Spec 134 Part B: a background job group's join (``job_terminal``) too.
# A send whose agent could not start (2026-11-09): the manager's start-failure
# row (``start_failed``, agent_manager._record_start_failure) and a pinned
# worker's (``sub_agent_dispatch_failed``) are the session's answer — the
# failure the user has to see — so the Workbench, the badge and left-off show
# it instead of a "Starting…" card that never resolves.
REPLY_META_EVENTS = frozenset({"sub_agent_terminal", "interaction_required",
                               "job_terminal", "start_failed",
                               "sub_agent_dispatch_failed"})


def index_path(sessions_dir: str) -> str:
    return os.path.join(sessions_dir, INDEX_FILENAME)


# ---- worker thread ids (session import dedup, 2026-11-24) -----------------
#
# ``session_import.orbital_thread_ids`` needs the ``sub_agent_thread`` ids of
# every session file in the folder, which means reading each file in full —
# seconds across all projects on the first Workbench feed after a start. The
# index keeps them in a nullable ``thread_ids`` column (a JSON list; NULL =
# unknown, read the file). Only ``store_thread_ids`` fills it, and only on a
# row whose (mtime_ns, size) still matches the file the ids were read from;
# every rewrite of a row by the index itself (``INSERT OR REPLACE``) leaves it
# NULL again. No version bump: an index without the column gets it added and
# keeps its rows, and the previous build's explicit-column SELECT / INSERT
# ignore it.

def _ensure_thread_ids_column(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
    if "thread_ids" not in cols:
        conn.execute("ALTER TABLE sessions ADD COLUMN thread_ids TEXT")


def _index_uri(index_file: str, mode: str, path_cls=pathlib.Path) -> str:
    """The ``file:`` URI of an absolute index path. Built by pathlib, never by
    string concatenation: a Windows drive path becomes ``file:///C:/…`` and
    ``%``, ``#``, ``?``, spaces and CJK are percent-encoded, so ``mode`` is
    the only query. A UNC path (``file://server/…``) is refused by SQLite;
    the callers then read the session files instead."""
    return f"{path_cls(index_file).as_uri()}?mode={mode}"


def _connect_existing(sessions_dir: str, mode: str) -> sqlite3.Connection:
    """A connection to the folder's index that never creates the file."""
    uri = _index_uri(os.path.abspath(index_path(sessions_dir)), mode)
    return sqlite3.connect(uri, uri=True, timeout=1.0,
                           isolation_level=None, check_same_thread=False)


def read_thread_ids(sessions_dir: str) -> dict[str, tuple[int, int, frozenset | None]]:
    """``fname -> (mtime_ns, size, ids)`` from the folder's index; ``ids`` is
    None when the row does not know them (every row of an index that
    predates the column). Empty when there is no index or it cannot be read."""
    out: dict[str, tuple[int, int, frozenset | None]] = {}
    try:
        conn = _connect_existing(sessions_dir, "ro")
        try:
            try:
                rows = conn.execute(
                    "SELECT fname, mtime_ns, size, thread_ids FROM sessions").fetchall()
            except sqlite3.OperationalError:
                rows = conn.execute(
                    "SELECT fname, mtime_ns, size, NULL FROM sessions").fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, OSError, ValueError):
        return out
    for fname, mtime_ns, size, raw in rows:
        ids = None
        if raw is not None:
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, list) and all(isinstance(i, str) for i in parsed):
                ids = frozenset(parsed)
        try:
            out[fname] = (int(mtime_ns), int(size), ids)
        except (TypeError, ValueError):
            continue
    return out


def store_thread_ids(sessions_dir: str,
                     items: list[tuple[str, int, int, frozenset]]) -> None:
    """Record ``(fname, mtime_ns, size, ids)`` on rows that still carry that
    exact stamp and no ids yet. Never creates the index or a row; best-effort."""
    if not items:
        return
    try:
        conn = _connect_existing(sessions_dir, "rw")
        try:
            _ensure_thread_ids_column(conn)
            conn.execute("BEGIN")
            conn.executemany(
                "UPDATE sessions SET thread_ids = ? WHERE fname = ? AND mtime_ns = ?"
                " AND size = ? AND thread_ids IS NULL",
                [(json.dumps(sorted(ids)), f, m, s) for f, m, s, ids in items])
            conn.execute("COMMIT")
        finally:
            conn.close()
    except (sqlite3.Error, OSError, ValueError):
        logger.debug("Could not record thread ids in %s", sessions_dir, exc_info=True)


def read_session_f1(path: str) -> str | None:
    """Head-only read of a session log's original F1 ``session_id``.

    The ``session_start`` meta carries it and every non-meta record stamps it
    too, so the first record with a ``session_id`` field IS the F1 — reading
    past it never changes the answer. Stops there; never parses the rest of
    the file (spec 107: the chat route's fallback used to, which made landing
    on a freshly minted id cost O(total session bytes) — 4 s on a 225 MB
    project). Torn lines before the first match are skipped. ``None`` when
    the file cannot be read or carries no ``session_id`` at all.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                sid = rec.get("session_id")
                if sid:
                    return sid
    except OSError:
        return None
    return None


def resolve_session_uuid(sessions_dir: str, identifier: str) -> str | None:
    """Resolve an F1 or F2 identifier to its JSONL stem (the F2 uuid), or None.

    The one resolver behind the chat read path (``_find_session_uuid_on_disk``)
    and hydrate-on-inject (``_load_session_from_disk``), so both answer the
    same question the same way:

    * ``{identifier}.jsonl`` exists → ``identifier`` (uuid addressing — how the
      sidebar names disk-only sessions; the common case, one ``stat``).
    * otherwise ``identifier`` is a legacy F1 chat id (``sess_*``/``default``)
      → scan every log by its HEAD only (``read_session_f1``) and return the
      stem of the newest-mtime match. F1 is not unique across rotated legacy
      logs, so "newest wins" is the tie-break; the first-in-listdir-order
      answer the chat route used to give was arbitrary on APFS.

    Cost is O(files), never O(bytes): a freshly minted id (no file yet) reads
    one record per log. Blocking disk I/O — call off the event loop.
    """
    if not os.path.isdir(sessions_dir):
        return None
    if os.path.isfile(os.path.join(sessions_dir, f"{identifier}.jsonl")):
        return identifier
    best: str | None = None
    best_mtime = -1.0
    for fname in os.listdir(sessions_dir):
        if not fname.endswith(".jsonl"):
            continue
        fpath = os.path.join(sessions_dir, fname)
        if read_session_f1(fpath) != identifier:
            continue
        try:
            mtime = os.path.getmtime(fpath)
        except OSError:
            continue
        if mtime > best_mtime:
            best_mtime = mtime
            best = fname[:-6]  # strip .jsonl
    return best


def is_reply_row(rec: dict) -> bool:
    """A row that answers the user: the agent's final text, a worker's
    terminal marker, a worker question, a queue signal, or an LLM error.
    Never the user's own row, a mid-turn tool step, or a dispatch ack.

    The session list exposes the timestamp of the last such row as
    ``last_reply_at`` (spec 108): "the agent finished / needs you" after the
    user's last message. A row shape this does not know is not a reply —
    a missed badge, never a false one. The client's twin is ``isReplyRow``
    (web/src/utils/chatTransform.ts); ``replyRowFixtures.json`` pins both.
    """
    # Spec 112 A6: rows the end-of-run memory record turn produced (and the
    # row that asked for it) never answer the user — the reply before them
    # is the reply.
    if rec.get("_kind") in BOOKKEEPING_KINDS:
        return False
    role = rec.get("role")
    if role == "assistant":
        return not rec.get("tool_calls")  # the final answer, not a tool step
    if role == "system":
        meta = rec.get("_meta") or {}
        if isinstance(meta, dict) and meta.get("event") in REPLY_META_EVENTS:
            return True
        # Changing the project's autonomy leaves a note for the model in every
        # loaded session. It answers nobody and the chat does not draw it, so
        # nothing could ever read it (spec 228).
        if str(rec.get("content") or "").startswith("[autonomy changed to "):
            return False
        # Task signal ("Task completed" / "Task blocked") or a management
        # notice that ends the turn (LLM error, cancelled).
        return rec.get("source") in ("queue_signal", "management")
    return False


def derive_disk_entry(path: str, uuid: str) -> dict | None:
    """The idle session-list row for one on-disk session log, or None.

    None means "not a sidebar session": an empty / meta-only log (a session
    becomes real with its first message), or a fanout worker thread
    (``session_kind: worker`` meta, spec 009 §3a). ``scope`` is not part of
    the row — it is live in-memory state the caller adds.

    Raises ``OSError`` when the file cannot be read.
    """
    from agent_os.agent.session import (
        _derive_name, is_machine_derived_name, trigger_type_of,
    )
    from agent_os.agents.retired import current_slug
    from agent_os.daemon_v2.session_live import TurnEndTracker

    stored_name = None  # name on the session_start meta, if present
    stored_pinned = False  # `pinned` on the same meta (spec 067)
    stored_pinned_target = None  # `pinned_target` (spec 074)
    stored_trigger_type = None  # `trigger_type` (spec 066 4b)
    stored_routed_by = None  # `routed_by` (spec 180); null once cleared
    imported_from = None  # session import (2026-10-21): {agent, native_id}
    worktree = None  # session worktree (2026-12-03): {path, branch, ...}
    supervisor = False  # supervisor mode is on
    origin = "chat"  # session_start meta origin; legacy logs → chat
    first_user_content = None  # for name backfill
    is_worker = False  # session_kind:"worker" meta (spec 009 fanout)
    first_real = None  # first non-meta (conversation) record
    last_real = None
    last_user_at = None  # timestamp of the last user row (spec 108)
    last_reply_at = None  # timestamp of the last reply-class row (spec 108)
    first_reply_at = None  # first reply-class row after the last user row (spec 228)
    ask_ids: list[str] = []  # asks this session opened, in order (spec 154)
    turn_end = TurnEndTracker()  # the last ended turn (spec 222 §5.4)
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue  # valid JSON but not a record — skipped like a torn line
            # Skip identity metadata (session_start, model_swap, …) — a log
            # with only meta records is not a real session.
            if rec.get("role") == "meta":
                if rec.get("event") == "session_start":
                    if rec.get("name") is not None:
                        stored_name = rec["name"]
                    if rec.get("origin"):
                        origin = rec["origin"]
                    if rec.get("pinned") is not None:
                        stored_pinned = bool(rec["pinned"])
                    if rec.get("pinned_target"):
                        # A retired slug reads as its successor (as in
                        # Session.load); the file keeps the old one.
                        stored_pinned_target = current_slug(rec["pinned_target"])
                    if rec.get("trigger_type"):
                        stored_trigger_type = rec["trigger_type"]
                    if rec.get("routed_by") in ("model", "agent", "fallback"):
                        stored_routed_by = rec["routed_by"]
                    if isinstance(rec.get("imported_from"), dict):
                        imported_from = rec["imported_from"]
                    if isinstance(rec.get("worktree"), dict) and isinstance(
                            rec["worktree"].get("path"), str):
                        worktree = rec["worktree"]
                    if isinstance(rec.get("supervisor"), dict):
                        supervisor = rec["supervisor"].get("on") is True
                elif rec.get("event") == "session_kind" and rec.get("kind") == "worker":
                    # Fanout native-worker session (spec 009 §3a): a one-shot,
                    # anonymous sub-task thread tagged immediately at
                    # construction. Never a sidebar entry — reachable only via
                    # transcript links in the fanout join summary / drill-in.
                    is_worker = True
                continue
            if first_real is None:
                first_real = rec
            turn_end.feed(rec)
            ask_id = ask_card_id(rec)
            if ask_id is not None and ask_id not in ask_ids:
                ask_ids.append(ask_id)
            if is_user_row(rec):
                if first_user_content is None:
                    first_user_content = rec.get("content")
                last_user_at = rec.get("timestamp")
                first_reply_at = None
            elif is_reply_row(rec):
                last_reply_at = rec.get("timestamp")
                first_reply_at = first_reply_at or last_reply_at
            last_real = rec
    if first_real is None or is_worker:
        return None
    last_activity_at = last_real.get("timestamp") if last_real is not None else None
    # Name: stored meta name wins — unless it is machine markup from the
    # pre-strip auto-namer ("[QUEUE ITEM…", "<attached_files>…"), which is
    # ignored so legacy sessions heal (mirrors Session.load); else derive from
    # the first user message (lazy backfill, in-memory only — no file
    # rewrite); else None.
    if stored_name is not None and not is_machine_derived_name(stored_name):
        name = stored_name
    else:
        name = _derive_name(first_user_content)
    # Address a disk-only session by its unique session_uuid: the F1
    # session_id on disk is often "default" and not unique across many prior
    # logs, which would shadow the active session and break the chat
    # endpoint's F1→F2 fast-path mapping. The uuid is unique and is what
    # callers use to load/act on (hydrate) the disk-only session.
    entry = {
        "session_id": uuid,
        "status": "idle",
        "session_uuid": uuid,
        "origin": origin,
        # Automation kind (spec 066 4b): stamped on the meta by new logs,
        # derived from the first user message (the trigger header) for old ones.
        "trigger_type": stored_trigger_type or trigger_type_of(first_user_content),
        "name": name,
        "pinned": stored_pinned,
        "pinned_target": stored_pinned_target,
        "routed_by": stored_routed_by,
        "last_terminal_event": None,
        "last_activity_at": last_activity_at,
        # Spec 108: who spoke last. The client badges a row whose reply is
        # newer than the user's last message and newer than the reply it
        # last showed; both are daemon-clock ISO strings.
        "last_user_at": last_user_at,
        "last_reply_at": last_reply_at,
        # Spec 228: where the answer to the user's last message begins; the
        # chat needs it to know whether the unread part is loaded.
        "first_reply_at": first_reply_at,
    }
    if ask_ids:
        # Spec 154 §5.3: the link from a session to the asks it opened (the
        # ASKS.md open event carries no session). Only when non-empty, so
        # almost every row keeps its exact shape.
        entry["ask_ids"] = ask_ids
    if turn_end.last is not None:
        # Spec 222 §5.4: the last ended turn, so "failed" survives a restart
        # without reading the log again. Internal: the list routes turn it
        # into ``last_turn`` and drop it.
        entry["_turn_end"] = turn_end.last
    if worktree is not None:
        # The session's working folder (2026-12-03): only such sessions
        # carry the key, so every other row keeps its exact shape.
        entry["worktree"] = {"path": worktree.get("path"),
                             "branch": worktree.get("branch")}
    if supervisor:
        entry["supervisor"] = True
    if imported_from is not None:
        # A materialized imported session (contract §6): the list dedupes the
        # native session's virtual entry on ``imported_from.native_id``, and
        # the sidebar keeps its "Imported" chip. Only these logs carry the
        # keys, so every other row keeps its exact shape.
        entry["imported_from"] = imported_from
        entry["imported"] = {
            "agent": imported_from.get("agent"),
            "native_id": imported_from.get("native_id"),
            "materialized": True,
        }
    return entry


class SessionIndex:
    """The index of one sessions directory.

    Rows live in an in-memory mirror (the hot path) backed by the SQLite
    file (what survives a restart). Every SQLite failure degrades to the
    mirror alone — the list stays correct, it just is not persisted — and a
    file that cannot be opened as a valid index is discarded and recreated.
    Thread-safe: the list is served from worker threads while a build may run
    on another.
    """

    def __init__(self, sessions_dir: str):
        self.sessions_dir = sessions_dir
        self.path = index_path(sessions_dir)
        self._lock = threading.RLock()
        # fname -> (mtime_ns, size, entry-or-None)
        self._rows: dict[str, tuple[int, int, dict | None]] = {}
        self.ready = False
        self.building = False

    # -- SQLite plumbing -------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=5.0, isolation_level=None,
                               check_same_thread=False)
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _open_checked(self) -> sqlite3.Connection:
        """Open the index, creating it if missing; raise if it is not a sound
        index of this version's schema."""
        conn = self._connect()
        try:
            (verdict,) = conn.execute("PRAGMA quick_check").fetchone()
            if verdict != "ok":
                raise sqlite3.DatabaseError(f"quick_check: {verdict}")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS index_meta ("
                " key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS sessions ("
                " fname TEXT PRIMARY KEY,"
                " mtime_ns INTEGER NOT NULL,"
                " size INTEGER NOT NULL,"
                " session_uuid TEXT,"
                " origin TEXT,"
                " trigger_type TEXT,"
                " name TEXT,"
                " last_activity_at TEXT,"
                " entry TEXT)"  # the list row as JSON; NULL = not a sidebar session
            )
            _ensure_thread_ids_column(conn)
            row = conn.execute(
                "SELECT value FROM index_meta WHERE key = 'version'"
            ).fetchone()
            if row is None or row[0] != INDEX_VERSION:
                conn.execute("DELETE FROM sessions")
                conn.execute(
                    "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('version', ?)",
                    (INDEX_VERSION,),
                )
            return conn
        except BaseException:
            conn.close()
            raise

    def _discard_file(self) -> None:
        for suffix in ("", "-journal", "-wal", "-shm"):
            try:
                os.remove(self.path + suffix)
            except FileNotFoundError:
                pass

    def load_rows(self) -> dict[str, tuple[int, int, dict | None]]:
        """Read every row from disk into the mirror (rebuilding a bad index).

        Returns the mirror. A missing file yields an empty index; a corrupt or
        unreadable one is deleted and recreated empty — the build that follows
        re-derives every row from the logs.
        """
        rows: dict[str, tuple[int, int, dict | None]] = {}
        try:
            try:
                conn = self._open_checked()
            except sqlite3.DatabaseError:
                logger.info("Session index %s is unreadable; rebuilding it", self.path)
                self._discard_file()
                conn = self._open_checked()
            try:
                for fname, mtime_ns, size, entry in conn.execute(
                    "SELECT fname, mtime_ns, size, entry FROM sessions"
                ):
                    try:
                        parsed = json.loads(entry) if entry is not None else None
                    except (TypeError, ValueError):
                        continue  # re-derived by the build
                    if parsed is not None and not isinstance(parsed, dict):
                        continue
                    rows[fname] = (int(mtime_ns), int(size), parsed)
            finally:
                conn.close()
        except (sqlite3.Error, OSError):
            logger.warning("Session index %s unavailable; serving the list from memory",
                           self.path, exc_info=True)
        with self._lock:
            self._rows = rows
        return rows

    def _write(self, upserts: list[tuple], deletes: list[str]) -> None:
        if not upserts and not deletes:
            return
        try:
            # Checked open, not a bare connect: if the file was deleted under a
            # running daemon this recreates a sound (empty) index instead of
            # failing on a missing table; the next start re-derives the rest.
            conn = self._open_checked()
            try:
                conn.execute("BEGIN")
                if upserts:
                    conn.executemany(
                        "INSERT OR REPLACE INTO sessions (fname, mtime_ns, size, session_uuid,"
                        " origin, trigger_type, name, last_activity_at, entry)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        upserts,
                    )
                if deletes:
                    conn.executemany("DELETE FROM sessions WHERE fname = ?",
                                     [(f,) for f in deletes])
                conn.execute("COMMIT")
            finally:
                conn.close()
        except (sqlite3.Error, OSError):
            logger.warning("Could not write the session index %s", self.path, exc_info=True)

    @staticmethod
    def _upsert_row(fname: str, st: os.stat_result, entry: dict | None) -> tuple:
        e = entry or {}
        return (
            fname, st.st_mtime_ns, st.st_size, e.get("session_uuid"), e.get("origin"),
            e.get("trigger_type"), e.get("name"), e.get("last_activity_at"),
            json.dumps(entry, ensure_ascii=False) if entry is not None else None,
        )

    # -- the API the list uses -------------------------------------------

    def get(self, fname: str, st: os.stat_result) -> tuple[bool, dict | None]:
        """``(True, row)`` when the indexed row is current for this stat,
        else ``(False, None)``. ``row`` may be None: "not a sidebar session"."""
        with self._lock:
            cached = self._rows.get(fname)
        if cached is None or cached[0] != st.st_mtime_ns or cached[1] != st.st_size:
            return False, None
        return True, cached[2]

    def put(self, fname: str, st: os.stat_result, entry: dict | None) -> None:
        self.put_many([(fname, st, entry)])

    def put_many(self, items: list[tuple[str, os.stat_result, dict | None]]) -> None:
        if not items:
            return
        with self._lock:
            for fname, st, entry in items:
                self._rows[fname] = (st.st_mtime_ns, st.st_size, entry)
            self._write([self._upsert_row(f, st, e) for f, st, e in items], [])

    def prune(self, present: set[str]) -> None:
        """Drop rows whose log file is gone."""
        with self._lock:
            gone = [f for f in self._rows if f not in present]
            if not gone:
                return
            for f in gone:
                del self._rows[f]
            self._write([], gone)
