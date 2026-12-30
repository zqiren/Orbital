# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sub-agent transcript — append-only JSONL log for one sub-agent's output."""

import json
import os
import re
import sys
from datetime import datetime, timezone
from functools import lru_cache


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Spec 241: the opening row of a carded dispatch, holding the whole brief its
# agent was given. No part of the agent's output.
BRIEF_CHUNK = "brief"


# Matches the "[Using tool: X]" text the SDK transport writes for a
# tool_activity chunk (see process_manager.py). Captures the tool name.
_TOOL_ACTIVITY_RE = re.compile(r"\[Using tool:\s*([^\]]+)\]")


def _parse_ts(value) -> "datetime | None":
    """Best-effort ISO-8601 parse; returns None on anything unparseable."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


# Spec 100: result fields a transcript row's ``metadata`` carries when its
# tool call finished (activity_translator.worker_display_meta).
_RESULT_KEYS = ("result_preview", "result_total_chars", "result_total_lines", "is_error")

# The one ACP status row with fixed, non-thought text (acp_sdk_transport's
# plan update). Legacy transcripts persisted no metadata, so a thought row is
# told apart from it by content alone.
_LEGACY_STATUS_TEXTS = frozenset({"Plan updated"})


@lru_cache(maxsize=1)
def _acp_handles() -> frozenset:
    """Slugs of the bundled agents on the ACP transport (``acp-sdk``).

    Only an ACP agent's legacy ``status`` rows were thought chunks; pty/pipe
    output parsers write "Thinking..." / "Loading..." placeholders as status
    rows too, and those must never render as thinking. Read once from the
    same bundled manifest directory the daemon's registry loads (app.py).
    Empty on any failure: no backfill beats a wrong one.
    """
    try:
        from agent_os.agents.registry import AgentRegistry
        if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
            manifests_dir = os.path.join(sys._MEIPASS, "agent_os", "agents", "manifests")
        else:
            manifests_dir = os.path.join(
                os.path.dirname(__file__), "..", "agents", "manifests")
        registry = AgentRegistry()
        registry.load_directory(manifests_dir)
        return frozenset(
            m.slug for m in registry.list_all()
            if str(getattr(m.runtime, "transport", "")).startswith("acp"))
    except Exception:
        return frozenset()


def _summarize_turn(entries: list) -> dict:
    """Summarize ONE turn's (boundary-free) chunks into the capsule-shaped dict::

        {
            "tool_rows": [{"name": "Write", "timestamp": "...", "duration_seconds": 1.2}, ...],
            "thinking": [{"content": "...", "after_tool": 0}, ...],
            "total_duration_seconds": 7.3,             # first→last chunk in the turn
            "response": "The file already exists ...",  # last response/message in the turn
            "chunk_count": 4,
            "tools_used": ["Write", "Bash", "Read"],   # de-duped, first-seen order
            "duration_seconds": 7.3,                    # alias of total_duration_seconds
            "stream_rows": [...],                       # spec 104: the turn in order
        }

    ``response`` is the LAST response/message chunk in THIS turn, or ``""`` if
    the turn produced none (errored / interrupted / tool-only). Callers MUST NOT
    alias a neighboring turn's text into an empty one.

    Tool rows (spec 100) are built from a row's ``metadata`` when it has one:
    the row also carries ``tool_call_id``, ``arguments`` and, once its result
    arrived (a ``tool_result`` row or a completion with the same id, updating
    the row in place — never a second row), ``result_preview`` [+ totals] and
    ``is_error``; its duration runs to the result. A row with no metadata
    (transcripts written before spec 100) falls back to the ``[Using tool: X]``
    name regex and a look-ahead duration (the gap to the following chunk).
    That fallback is also why codex/pi rows, whose text is ``[Running …]``,
    only appear once metadata exists.

    ``thinking`` lists the turn's non-empty thinking in order, each block with
    ``after_tool`` = the number of tool rows before it. Consecutive thinking
    rows merge into one block (stream fragments concatenate, whole blocks join
    as paragraphs). Legacy ACP thoughts (``status`` rows with no metadata,
    from an agent on the ACP transport only) are backfilled the same way.

    ``stream_rows`` (spec 104) is the turn in transcript order — what the
    live view showed, so a reload can render the same record: every tool
    row (the SAME dict object as in ``tool_rows``, plus ``"kind": "tool"``,
    so a result arriving later enriches both), every non-empty
    response/message as ``{"kind": "message", "content", "timestamp"}``, and
    every thinking block as ``{"kind": "thinking", "content", "timestamp"}``
    (merged exactly like ``thinking``). Rows the summary already ignores
    (``tool_result`` without metadata, ``error``, ``status`` placeholders,
    a ``tool_activity`` the regex does not match) add nothing here either.
    ``response`` still is the last message; the stream's last message row
    is that same text.
    """
    chunk_count = len(entries)
    response = ""
    tool_rows: list = []
    tools_used: list = []
    seen_tools: set = set()
    rows_by_id: dict = {}
    row_started: dict = {}
    thinking: list = []
    stream_rows: list = []
    # The stream row mirroring the latest thinking block (merges update both).
    stream_thinking: list = []
    last_was_thinking = False

    def _note_tool(name: str) -> None:
        if name not in seen_tools:
            seen_tools.add(name)
            tools_used.append(name)

    def _add_thinking(text: str, *, delta: bool, merge: bool, timestamp: str) -> None:
        if merge and thinking and thinking[-1]["after_tool"] == len(tool_rows):
            thinking[-1]["content"] += text if delta else "\n\n" + text
            stream_thinking[-1]["content"] = thinking[-1]["content"]
        elif text.strip():
            thinking.append({"content": text, "after_tool": len(tool_rows)})
            stream_thinking.append(
                {"kind": "thinking", "content": text, "timestamp": timestamp})
            stream_rows.append(stream_thinking[-1])

    def _add_tool_row(row: dict) -> None:
        row["kind"] = "tool"
        tool_rows.append(row)
        stream_rows.append(row)

    first_ts = None
    last_ts = None
    for e in entries:
        ts = _parse_ts(e.get("timestamp"))
        if ts is not None:
            if first_ts is None:
                first_ts = ts
            last_ts = ts

    for idx, e in enumerate(entries):
        chunk_type = e.get("chunk_type")
        content = e.get("content") or ""
        meta = e.get("metadata") if isinstance(e.get("metadata"), dict) else None
        ts = _parse_ts(e.get("timestamp"))
        was_thinking, last_was_thinking = last_was_thinking, False

        if chunk_type in ("tool_activity", "tool_result") and meta:
            tool_call_id = meta.get("tool_call_id") or ""
            row = rows_by_id.get(tool_call_id) if tool_call_id else None
            if row is None:
                if chunk_type == "tool_result" and not meta.get("tool_name"):
                    continue  # a result for a call this turn never showed
                name = str(meta.get("tool_name") or "tool")
                row = {
                    "name": name,
                    "timestamp": e.get("timestamp") or "",
                    "duration_seconds": 0.0,
                }
                if tool_call_id:
                    row["tool_call_id"] = tool_call_id
                    rows_by_id[tool_call_id] = row
                row_started[id(row)] = ts
                _add_tool_row(row)
                _note_tool(name)
            elif meta.get("tool_name") and row["name"] == "tool":
                row["name"] = str(meta["tool_name"])
                _note_tool(row["name"])
            if meta.get("arguments"):
                # The latest arguments win: codex completes a webSearch with
                # the query its start lacked, ACP progress adds raw input.
                row["arguments"] = meta["arguments"]
            if "result_preview" in meta:
                for key in _RESULT_KEYS:
                    if key in meta:
                        row[key] = meta[key]
                started = row_started.get(id(row))
                if started is not None and ts is not None:
                    row["duration_seconds"] = round(
                        max(0.0, (ts - started).total_seconds()), 1)
            continue

        if chunk_type == "tool_activity":
            m = _TOOL_ACTIVITY_RE.search(content)
            if not m:
                continue
            name = m.group(1).strip()
            if not name:
                continue
            next_ts = _parse_ts(entries[idx + 1].get("timestamp")) if idx + 1 < len(entries) else None
            dur = 0.0
            if ts is not None and next_ts is not None:
                dur = max(0.0, (next_ts - ts).total_seconds())
            _add_tool_row({
                "name": name,
                "timestamp": e.get("timestamp") or "",
                "duration_seconds": round(dur, 1),
            })
            _note_tool(name)
        elif chunk_type == "thinking" and content:
            _add_thinking(content, delta=bool(meta and meta.get("delta")),
                          merge=was_thinking, timestamp=e.get("timestamp") or "")
            last_was_thinking = True
        elif (chunk_type == "status" and meta is None and content.strip()
                and content not in _LEGACY_STATUS_TEXTS
                and e.get("source") in _acp_handles()):
            # D4 backfill: an old ACP thought chunk (streamed fragments).
            _add_thinking(content, delta=True, merge=was_thinking,
                          timestamp=e.get("timestamp") or "")
            last_was_thinking = True
        elif chunk_type in ("response", "message") or chunk_type is None:
            if content:
                response = content
                stream_rows.append({
                    "kind": "message",
                    "content": content,
                    "timestamp": e.get("timestamp") or "",
                })

    # Metadata rows whose result never arrived: look-ahead duration, as legacy.
    for row in tool_rows:
        if "tool_call_id" in row and "result_preview" not in row:
            started = row_started.get(id(row))
            if started is not None and last_ts is not None:
                row["duration_seconds"] = round(
                    max(0.0, (last_ts - started).total_seconds()), 1)

    total_duration_seconds = 0.0
    if first_ts is not None and last_ts is not None:
        total_duration_seconds = round(max(0.0, (last_ts - first_ts).total_seconds()), 1)

    return {
        "tool_rows": tool_rows,
        "thinking": thinking,
        "total_duration_seconds": total_duration_seconds,
        "response": response,
        "chunk_count": chunk_count,
        # Back-compat aliases.
        "tools_used": tools_used,
        "duration_seconds": total_duration_seconds,
        # Spec 104: the turn in order (tool rows shared with tool_rows).
        "stream_rows": stream_rows,
    }


def read_sub_agent_summary(transcript_path: str, *,
                           include_in_flight: bool = False) -> "list | None":
    """Read a sub-agent JSONL transcript → a LIST of per-turn summary dicts.

    The transcript is split into turns on ``chunk_type="turn_complete"``
    boundary rows (ProcessManager appends one at each terminal turn). A
    boundary stamped with a dispatch_id closes the rows stamped with that
    same id, wherever they sit: workers run per session, so two sessions'
    turns can interleave in this one file. Unstamped rows split by position:
    a boundary with no stamped rows of its own closes every unstamped row
    since the previous such boundary. Returns one ``_summarize_turn`` dict
    per completed turn, in boundary order.

    Each turn dict also carries ``"dispatch_id"``: the id stamped on the
    boundary row that closed it (TASK-dispatch-id-pairing), or ``None`` when
    the boundary carries none (legacy data written before dispatch_ids
    existed) or there is no boundary at all (flat legacy transcript). The
    chat renderer (``_interleave_sub_agent_summaries``) joins a dispatch
    marker to its turn by this id — NOT by position — since a transcript
    spans many chat sessions and positional pairing only lines up for the
    file's first session.

    Rules:
    - Trailing chunks AFTER the last boundary are an in-flight turn → NOT
      returned (they get a bubble on a later reload, once complete).
    - A transcript with ZERO boundaries is a legacy/flat file → ONE turn (the
      whole file). Retroactivity guard for pre-boundary transcripts.
    - Boundary rows are split out before summarizing, so they never count toward
      a turn's ``chunk_count`` or duration.

    ``include_in_flight`` (spec 100): every dispatch_id with stamped rows and
    no boundary is also returned, as a turn with ``"in_flight": True``
    (ProcessManager stamps the id on every row). A turn that died without a
    boundary is returned too; the chat join decides from the session whether
    it still runs. Turns are then ordered by where they end (a boundary, or
    an open turn's last row). Unstamped rows with no boundary after them
    (written before spec 100) are still dropped: nothing could join them to
    a marker.

    A boundary with a ``status`` (spec 241: an agent the worker started
    itself) puts it on its turn, with the boundary's time as ``ended_at``.
    Brief rows are left out (``read_sub_agent_briefs``).

    Returns ``None`` when the file does not exist, is empty, or contains no
    parseable JSON lines. Malformed individual lines are skipped, not fatal.
    """
    if not transcript_path or not os.path.exists(transcript_path):
        return None

    entries: list = []
    try:
        with open(transcript_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(entry, dict) and entry.get("chunk_type") != BRIEF_CHUNK:
                    entries.append(entry)
    except OSError:
        return None

    if not entries:
        return None

    # Two sessions running the same worker append to this one file at once,
    # so a turn is the rows stamped with ITS dispatch_id: a boundary with id
    # X closes exactly the rows stamped X. Unstamped rows (files written
    # before rows were stamped, self-initiated turns) keep the positional
    # rule: the next boundary that closes no stamped rows of its own takes
    # every unstamped row since the last such boundary. Each turn is
    # (position it ends at, rows, dispatch_id, in_flight).
    turns: list = []
    open_by_id: dict = {}
    last_row_at: dict = {}
    loose: list = []
    ends: dict = {}
    boundary_seen = False
    for idx, e in enumerate(entries):
        dispatch_id = e.get("dispatch_id")
        if e.get("chunk_type") == "turn_complete":
            boundary_seen = True
            if e.get("status"):
                ends[dispatch_id] = {"status": e["status"],
                                     "ended_at": e.get("timestamp") or ""}
            if dispatch_id and dispatch_id in open_by_id:
                turns.append((idx, open_by_id.pop(dispatch_id), dispatch_id, False))
            else:
                turns.append((idx, loose, dispatch_id, False))
                loose = []
        elif dispatch_id:
            open_by_id.setdefault(dispatch_id, []).append(e)
            last_row_at[dispatch_id] = idx
        else:
            loose.append(e)
    if include_in_flight:
        # Every stamped dispatch with no boundary yet. One that died without
        # a boundary is in here too; the chat join decides from the session
        # whether it still runs. Placed where its last row is, so a dead
        # turn never reads as the newest one.
        turns += [(last_row_at[d], rows, d, True) for d, rows in open_by_id.items()]
        turns.sort(key=lambda t: t[0])
    if not boundary_seen and not turns:
        # Legacy flat transcript (no boundary) → the whole file is one turn,
        # with no boundary to source a dispatch_id from.
        turns = [(0, entries, None, False)]

    result = []
    for _end, turn_entries, dispatch_id, in_flight in turns:
        summary = _summarize_turn(turn_entries)
        summary["dispatch_id"] = dispatch_id
        if in_flight:
            summary["in_flight"] = True
        summary.update(ends.get(dispatch_id, {}))
        result.append(summary)
    return result


def read_sub_agent_briefs(transcript_path: str) -> dict:
    """``{dispatch_id: brief}`` of the transcript's brief rows (spec 241)."""
    briefs: dict = {}
    with open(transcript_path, "r", encoding="utf-8") as f:
        for line in f:
            if f'"{BRIEF_CHUNK}"' not in line:
                continue  # parse only what can be one
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict) and entry.get("chunk_type") == BRIEF_CHUNK:
                briefs[entry.get("dispatch_id")] = entry.get("content") or ""
    return briefs


class SubAgentTranscript:
    """Append-only JSONL log for one sub-agent's output within a project."""

    def __init__(self, workspace: str, handle: str, transcript_id: str):
        from agent_os.agent.project_paths import ProjectPaths
        self.workspace = workspace
        self._dir = ProjectPaths(workspace).sub_agent_dir(handle)
        os.makedirs(self._dir, exist_ok=True)
        self._filename = f"{transcript_id}.jsonl"
        self._filepath = os.path.join(self._dir, self._filename)
        # Open in append mode: a reused id (BACKLOG 005 §4b) keeps prior turns;
        # a fresh id starts empty.
        open(self._filepath, "a", encoding="utf-8").close()
        # Update latest pointer (use .latest text file on Windows)
        self._update_latest()

    @classmethod
    def open_for_handle(cls, workspace: str, handle: str,
                        *, fresh: bool = False) -> "SubAgentTranscript":
        """Resume the per-(workspace, handle) transcript, or mint a new one.

        BACKLOG 005 §4b: a respawn must keep the UI's ``.latest`` transcript
        CONTINUOUS instead of pointing at a fresh empty file every time. When a
        valid ``.latest`` pointer already exists for the handle, reuse that
        filename (append mode) rather than minting a new ``str(uuid4())[:8]``
        id. A new id is minted only when ``.latest`` is missing/corrupt or its
        target file no longer exists.

        ``fresh=True`` (§4d reset) ALWAYS mints a new id, bypassing reuse — the
        prior transcript stays on disk (archived), and ``.latest`` re-points at
        the new file.
        """
        from agent_os.agent.project_paths import ProjectPaths
        from uuid import uuid4

        if not fresh:
            sub_dir = ProjectPaths(workspace).sub_agent_dir(handle)
            existing = cls._read_latest_id(sub_dir)
            if existing is not None:
                return cls(workspace, handle, existing)
        return cls(workspace, handle, str(uuid4())[:8])

    @staticmethod
    def _read_latest_id(sub_dir: str) -> "str | None":
        """Return the transcript id (filename stem) ``.latest`` points at, when
        the pointed-at file still exists; else None (mint a new one).
        """
        latest_path = os.path.join(sub_dir, ".latest")
        try:
            with open(latest_path, "r", encoding="utf-8") as f:
                filename = f.read().strip()
        except OSError:
            return None
        if not filename:
            return None
        # The pointer must reference a real file — a dangling pointer (the file
        # was deleted/pruned) means start fresh, not append to a ghost path.
        if not os.path.isfile(os.path.join(sub_dir, filename)):
            return None
        # __init__ rebuilds the filename as f"{transcript_id}.jsonl", so recover
        # the stem here to round-trip cleanly.
        if filename.endswith(".jsonl"):
            return filename[: -len(".jsonl")]
        return filename

    def _update_latest(self) -> None:
        """Point latest to current transcript."""
        latest_path = os.path.join(self._dir, ".latest")
        try:
            with open(latest_path, "w", encoding="utf-8") as f:
                f.write(self._filename)
        except OSError:
            pass

    def append_brief(self, handle: str, brief: str, dispatch_id: str) -> None:
        """The dispatch's opening row: what its agent was asked (spec 241)."""
        self.append({"source": handle, "content": brief,
                     "chunk_type": BRIEF_CHUNK, "dispatch_id": dispatch_id})

    def append(self, entry: dict) -> None:
        """Append one JSON line. Entry should have: source, content, timestamp, chunk_type."""
        if "timestamp" not in entry:
            entry["timestamp"] = _now()
        line = json.dumps(entry, ensure_ascii=False)
        with open(self._filepath, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    @property
    def filepath(self) -> str:
        """Return the absolute path to the transcript file."""
        return self._filepath

    @classmethod
    def read(cls, filepath: str) -> list[dict]:
        """Read all entries from a transcript file."""
        entries = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return entries
