# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for read_sub_agent_summary.

`read_sub_agent_summary` turns a sub-agent's own JSONL transcript into a
**list of per-turn** summary dicts (one element per `turn_complete`-delimited
turn), each shaped `{tools_used, tool_rows, total_duration_seconds, response,
chunk_count, duration_seconds}`.

Contract (TASK-subagent-last-message-display):
- A transcript is split on `chunk_type="turn_complete"` boundary rows.
- Each completed turn = the chunks BEFORE a boundary (the boundary closes it).
- Trailing chunks after the last boundary = an in-flight turn → NOT returned.
- A transcript with ZERO boundaries (legacy flat file) = ONE turn (whole file).
- Boundary rows are excluded from `chunk_count` and duration tallies.
- Missing / empty / unparseable transcript → None.
"""

from __future__ import annotations

import json

from agent_os.daemon_v2.sub_agent_transcript import read_sub_agent_summary


def _write_transcript(path, entries):
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


def _boundary(ts):
    """A turn_complete delimiter row (empty content — must not render)."""
    return {"source": "claude-code", "content": "", "chunk_type": "turn_complete",
            "timestamp": ts}


# ---------------------------------------------------------------------------
# Single-turn (legacy flat, zero boundaries) — list of exactly one element
# ---------------------------------------------------------------------------

def test_summary_reader_parses_tools_response_and_duration(tmp_path):
    p = tmp_path / "claude-code" / "abc.jsonl"
    p.parent.mkdir(parents=True)
    _write_transcript(p, [
        {"source": "claude-code", "content": "[Using tool: Write]", "chunk_type": "tool_activity",
         "timestamp": "2026-05-28T12:00:00+00:00"},
        {"source": "claude-code", "content": "[Using tool: Bash]", "chunk_type": "tool_activity",
         "timestamp": "2026-05-28T12:00:02+00:00"},
        {"source": "claude-code", "content": "[Using tool: Read]", "chunk_type": "tool_activity",
         "timestamp": "2026-05-28T12:00:03+00:00"},
        {"source": "claude-code", "content": "The file already exists with the correct primes.",
         "chunk_type": "response", "timestamp": "2026-05-28T12:00:04+00:00"},
    ])

    summary = read_sub_agent_summary(str(p))
    assert isinstance(summary, list)
    assert len(summary) == 1
    turn = summary[0]
    assert turn["tools_used"] == ["Write", "Bash", "Read"]
    assert turn["response"] == "The file already exists with the correct primes."
    assert turn["total_duration_seconds"] > 0  # 4 seconds between first and last
    assert turn["chunk_count"] == 4


def test_summary_reader_per_tool_rows_with_timing(tmp_path):
    """Per-tool rows in chronological order, each with a positive duration."""
    p = tmp_path / "run.jsonl"
    _write_transcript(p, [
        {"content": "[Using tool: Write]", "chunk_type": "tool_activity", "timestamp": "2026-05-28T12:00:00+00:00"},
        {"content": "[Using tool: Bash]",  "chunk_type": "tool_activity", "timestamp": "2026-05-28T12:00:02+00:00"},
        {"content": "[Using tool: Read]",  "chunk_type": "tool_activity", "timestamp": "2026-05-28T12:00:03+00:00"},
        {"content": "done", "chunk_type": "response", "timestamp": "2026-05-28T12:00:07+00:00"},
    ])
    summary = read_sub_agent_summary(str(p))
    assert isinstance(summary, list) and len(summary) == 1
    rows = summary[0]["tool_rows"]
    assert [r["name"] for r in rows] == ["Write", "Bash", "Read"]  # chronological
    assert rows[0]["duration_seconds"] == 2.0
    assert rows[1]["duration_seconds"] == 1.0
    assert rows[2]["duration_seconds"] == 4.0
    assert all(r["duration_seconds"] > 0 for r in rows)
    assert summary[0]["total_duration_seconds"] == 7.0  # 12:00:00 → 12:00:07


def test_summary_reader_dedupes_repeated_tools_in_first_seen_order(tmp_path):
    p = tmp_path / "t.jsonl"
    _write_transcript(p, [
        {"content": "[Using tool: Read]", "chunk_type": "tool_activity", "timestamp": "2026-05-28T12:00:00+00:00"},
        {"content": "[Using tool: Read]", "chunk_type": "tool_activity", "timestamp": "2026-05-28T12:00:01+00:00"},
        {"content": "[Using tool: Bash]", "chunk_type": "tool_activity", "timestamp": "2026-05-28T12:00:02+00:00"},
        {"content": "done", "chunk_type": "response", "timestamp": "2026-05-28T12:00:02+00:00"},
    ])
    summary = read_sub_agent_summary(str(p))
    assert summary[0]["tools_used"] == ["Read", "Bash"]


def test_summary_reader_last_response_wins_within_a_turn(tmp_path):
    """Within ONE turn (no boundary), the last response chunk wins."""
    p = tmp_path / "t.jsonl"
    _write_transcript(p, [
        {"content": "first", "chunk_type": "response", "timestamp": "2026-05-28T12:00:00+00:00"},
        {"content": "[Using tool: Read]", "chunk_type": "tool_activity", "timestamp": "2026-05-28T12:00:01+00:00"},
        {"content": "final answer", "chunk_type": "response", "timestamp": "2026-05-28T12:00:02+00:00"},
    ])
    summary = read_sub_agent_summary(str(p))
    assert len(summary) == 1
    assert summary[0]["response"] == "final answer"


# ---------------------------------------------------------------------------
# Missing / empty transcript → None (unchanged)
# ---------------------------------------------------------------------------

def test_summary_reader_missing_file_returns_none():
    assert read_sub_agent_summary("/nonexistent/path/xyz.jsonl") is None
    assert read_sub_agent_summary("") is None


def test_summary_reader_empty_file_returns_none(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    assert read_sub_agent_summary(str(p)) is None


def test_summary_reader_only_blank_lines_returns_none(tmp_path):
    p = tmp_path / "blank.jsonl"
    p.write_text("\n\n  \n", encoding="utf-8")
    assert read_sub_agent_summary(str(p)) is None


def test_summary_reader_skips_malformed_lines(tmp_path):
    p = tmp_path / "mixed.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        f.write("not json at all\n")
        f.write(json.dumps({"content": "[Using tool: Glob]", "chunk_type": "tool_activity",
                             "timestamp": "2026-05-28T12:00:00+00:00"}) + "\n")
        f.write("{ broken\n")
        f.write(json.dumps({"content": "ok", "chunk_type": "response",
                             "timestamp": "2026-05-28T12:00:01+00:00"}) + "\n")
    summary = read_sub_agent_summary(str(p))
    assert isinstance(summary, list) and len(summary) == 1
    assert summary[0]["tools_used"] == ["Glob"]
    assert summary[0]["response"] == "ok"
    assert summary[0]["chunk_count"] == 2  # only the 2 valid JSON lines


# ---------------------------------------------------------------------------
# Multi-turn — the heart of the task (R1–R4 from TASK Step 1)
# ---------------------------------------------------------------------------

def test_R1_two_turns_each_keeps_its_own_final_response_no_aliasing(tmp_path):
    """Two turn_complete-delimited turns → 2 elements, each its own response."""
    p = tmp_path / "two-turns.jsonl"
    _write_transcript(p, [
        {"content": "[Using tool: Read]", "chunk_type": "tool_activity", "timestamp": "2026-06-13T10:00:00+00:00"},
        {"content": "TURN-1", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
        _boundary("2026-06-13T10:00:02+00:00"),
        {"content": "TURN-2", "chunk_type": "response", "timestamp": "2026-06-13T10:00:05+00:00"},
        _boundary("2026-06-13T10:00:06+00:00"),
    ])
    summary = read_sub_agent_summary(str(p))
    assert isinstance(summary, list)
    assert len(summary) == 2
    assert summary[0]["response"] == "TURN-1"
    assert summary[1]["response"] == "TURN-2"
    # Boundary rows excluded from chunk_count.
    assert summary[0]["chunk_count"] == 2   # Read + TURN-1 (not the boundary)
    assert summary[1]["chunk_count"] == 1   # TURN-2 (not the boundary)


def test_R2_errored_turn_has_empty_response_not_aliased(tmp_path):
    """Turn 1 succeeds; turn 2 errors with no final response → turn 2 response
    is empty, NEVER turn 1's text aliased in (DIAGNOSIS Q3/C1)."""
    p = tmp_path / "errored.jsonl"
    _write_transcript(p, [
        {"content": "TURN-1 fixed auth.py", "chunk_type": "response", "timestamp": "2026-06-13T10:00:00+00:00"},
        _boundary("2026-06-13T10:00:01+00:00"),
        {"content": "[Using tool: Bash]", "chunk_type": "tool_activity", "timestamp": "2026-06-13T10:00:02+00:00"},
        {"content": "boom", "chunk_type": "error", "timestamp": "2026-06-13T10:00:03+00:00"},
        _boundary("2026-06-13T10:00:04+00:00"),
    ])
    summary = read_sub_agent_summary(str(p))
    assert len(summary) == 2
    assert summary[0]["response"] == "TURN-1 fixed auth.py"
    assert summary[1]["response"] == ""                    # errored turn: no response chunk
    assert summary[1]["response"] != "TURN-1 fixed auth.py"  # no cross-turn aliasing
    assert summary[1]["tools_used"] == ["Bash"]            # its own tools preserved


def test_R3_tool_only_turn_has_empty_response_no_neighbor_aliasing(tmp_path):
    """A turn with tool rows but no response chunk → empty response, tools kept,
    neighbor's text NOT aliased in (DIAGNOSIS Q3/C4)."""
    p = tmp_path / "toolonly.jsonl"
    _write_transcript(p, [
        {"content": "[Using tool: Write]", "chunk_type": "tool_activity", "timestamp": "2026-06-13T10:00:00+00:00"},
        _boundary("2026-06-13T10:00:01+00:00"),
        {"content": "real answer", "chunk_type": "response", "timestamp": "2026-06-13T10:00:02+00:00"},
        _boundary("2026-06-13T10:00:03+00:00"),
    ])
    summary = read_sub_agent_summary(str(p))
    assert len(summary) == 2
    assert summary[0]["response"] == ""               # tool-only turn
    assert summary[0]["tools_used"] == ["Write"]
    assert summary[1]["response"] == "real answer"


def test_R4_legacy_flat_transcript_zero_boundaries_is_one_turn(tmp_path):
    """Retroactivity: a pre-boundary flat transcript → a 1-element list."""
    p = tmp_path / "legacy.jsonl"
    _write_transcript(p, [
        {"content": "[Using tool: Read]", "chunk_type": "tool_activity", "timestamp": "2026-06-13T10:00:00+00:00"},
        {"content": "legacy answer", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
    ])
    summary = read_sub_agent_summary(str(p))
    assert isinstance(summary, list)
    assert len(summary) == 1
    assert summary[0]["response"] == "legacy answer"
    assert summary[0]["tools_used"] == ["Read"]


def test_trailing_inflight_turn_after_last_boundary_is_dropped(tmp_path):
    """A new transcript with one completed turn (boundary) + trailing in-flight
    chunks (no closing boundary) → only the completed turn is returned."""
    p = tmp_path / "inflight.jsonl"
    _write_transcript(p, [
        {"content": "DONE-1", "chunk_type": "response", "timestamp": "2026-06-13T10:00:00+00:00"},
        _boundary("2026-06-13T10:00:01+00:00"),
        {"content": "[Using tool: Bash]", "chunk_type": "tool_activity", "timestamp": "2026-06-13T10:00:02+00:00"},
        {"content": "still working...", "chunk_type": "response", "timestamp": "2026-06-13T10:00:03+00:00"},
    ])
    summary = read_sub_agent_summary(str(p))
    assert len(summary) == 1                       # in-flight 2nd turn not yet a slice
    assert summary[0]["response"] == "DONE-1"


# ---------------------------------------------------------------------------
# dispatch_id (TASK-dispatch-id-pairing): each turn carries the id of the
# boundary row that closed it, so the chat renderer can identity-join a
# marker to ITS OWN turn instead of pairing by position.
# ---------------------------------------------------------------------------

def _boundary_with_id(ts, dispatch_id):
    row = _boundary(ts)
    row["dispatch_id"] = dispatch_id
    return row


def test_turn_carries_dispatch_id_from_its_closing_boundary(tmp_path):
    p = tmp_path / "ids.jsonl"
    _write_transcript(p, [
        {"content": "TURN-1", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
        _boundary_with_id("2026-06-13T10:00:02+00:00", "sessA:aaaa1111"),
        {"content": "TURN-2", "chunk_type": "response", "timestamp": "2026-06-13T10:01:01+00:00"},
        _boundary_with_id("2026-06-13T10:01:02+00:00", "sessB:bbbb2222"),
    ])
    summary = read_sub_agent_summary(str(p))
    assert len(summary) == 2
    assert summary[0]["dispatch_id"] == "sessA:aaaa1111"
    assert summary[1]["dispatch_id"] == "sessB:bbbb2222"
    assert summary[0]["response"] == "TURN-1"
    assert summary[1]["response"] == "TURN-2"


def test_legacy_boundary_without_dispatch_id_yields_none(tmp_path):
    """Pre-migration data: boundary rows exist but carry no dispatch_id yet."""
    p = tmp_path / "legacy_boundary.jsonl"
    _write_transcript(p, [
        {"content": "OLD TURN", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
        _boundary("2026-06-13T10:00:02+00:00"),  # no dispatch_id key at all
    ])
    summary = read_sub_agent_summary(str(p))
    assert len(summary) == 1
    assert summary[0]["dispatch_id"] is None


def test_flat_legacy_transcript_zero_boundaries_has_none_dispatch_id(tmp_path):
    """A pre-boundary flat transcript (no turn_complete rows at all) has no
    boundary to source an id from — dispatch_id is None."""
    p = tmp_path / "flat.jsonl"
    _write_transcript(p, [
        {"content": "legacy answer", "chunk_type": "response", "timestamp": "2026-06-13T10:00:00+00:00"},
    ])
    summary = read_sub_agent_summary(str(p))
    assert len(summary) == 1
    assert summary[0]["dispatch_id"] is None


# ---------------------------------------------------------------------------
# Spec 104: the ordered stream — every intermediate message, in transcript
# order, interleaved with the tool rows. ``response`` (last wins) and
# ``tool_rows`` are unchanged; the stream is additive.
# ---------------------------------------------------------------------------

def test_stream_rows_keep_messages_and_tools_in_transcript_order(tmp_path):
    p = tmp_path / "stream.jsonl"
    _write_transcript(p, [
        {"content": "[Using tool: Bash]", "chunk_type": "tool_activity", "timestamp": "2026-10-08T12:00:00+00:00"},
        {"content": "A", "chunk_type": "response", "timestamp": "2026-10-08T12:00:01+00:00"},
        {"content": "[Using tool: Write]", "chunk_type": "tool_activity", "timestamp": "2026-10-08T12:00:02+00:00"},
        {"content": "B", "chunk_type": "response", "timestamp": "2026-10-08T12:00:03+00:00"},
    ])
    (turn,) = read_sub_agent_summary(str(p))
    # Unchanged contract.
    assert turn["response"] == "B"
    assert [r["name"] for r in turn["tool_rows"]] == ["Bash", "Write"]
    # The stream.
    stream = turn["stream_rows"]
    assert [r["kind"] for r in stream] == ["tool", "message", "tool", "message"]
    assert [r["content"] for r in stream if r["kind"] == "message"] == ["A", "B"]
    assert stream[1]["timestamp"] == "2026-10-08T12:00:01+00:00"
    # §3.5: the stream's tool rows ARE the tool_rows dicts (same objects), so
    # any later enrichment of a tool row flows into the stream.
    assert stream[0] is turn["tool_rows"][0]
    assert stream[2] is turn["tool_rows"][1]
    assert stream[0]["name"] == "Bash" and stream[0]["duration_seconds"] == 1.0


def test_stream_rows_skip_rows_the_summary_already_skips(tmp_path):
    """tool_result / error / status / non-matching tool_activity (codex's
    ``[Running command: …]``) produce no stream row — exactly as they produce
    no tool row and no response today."""
    p = tmp_path / "skip.jsonl"
    _write_transcript(p, [
        {"content": "[Running command: ls]", "chunk_type": "tool_activity", "timestamp": "2026-10-08T12:00:00+00:00"},
        {"content": "Tool result received", "chunk_type": "tool_result", "timestamp": "2026-10-08T12:00:01+00:00"},
        {"content": "Reconnecting... 2/5", "chunk_type": "error", "timestamp": "2026-10-08T12:00:02+00:00"},
        {"content": "Thinking...", "chunk_type": "status", "timestamp": "2026-10-08T12:00:03+00:00"},
        {"content": "", "chunk_type": "response", "timestamp": "2026-10-08T12:00:04+00:00"},
        {"content": "only text", "chunk_type": "response", "timestamp": "2026-10-08T12:00:05+00:00"},
    ])
    (turn,) = read_sub_agent_summary(str(p))
    assert turn["response"] == "only text"
    assert turn["tool_rows"] == []
    assert turn["stream_rows"] == [
        {"kind": "message", "content": "only text", "timestamp": "2026-10-08T12:00:05+00:00"},
    ]


def test_stream_rows_metadata_result_updates_its_row_in_place(tmp_path):
    """Spec 100 rows: a call's result (a tool_result row with the same id)
    enriches the existing stream row; it never adds a second one."""
    p = tmp_path / "meta.jsonl"
    _write_transcript(p, [
        {"content": "[Using tool: Read]", "chunk_type": "tool_activity", "timestamp": "2026-10-08T12:00:00+00:00",
         "metadata": {"tool_call_id": "tu1", "tool_name": "Read", "arguments": {"file_path": "a.txt"}}},
        {"content": "I read it; now writing.", "chunk_type": "response", "timestamp": "2026-10-08T12:00:01+00:00"},
        {"content": "", "chunk_type": "tool_result", "timestamp": "2026-10-08T12:00:02+00:00",
         "metadata": {"tool_call_id": "tu1", "result_preview": "hello", "is_error": False}},
        {"content": "Done.", "chunk_type": "response", "timestamp": "2026-10-08T12:00:03+00:00"},
    ])
    (turn,) = read_sub_agent_summary(str(p))
    stream = turn["stream_rows"]
    assert [r["kind"] for r in stream] == ["tool", "message", "message"]
    assert stream[0]["result_preview"] == "hello"
    assert stream[0]["tool_call_id"] == "tu1"
    assert stream[0] is turn["tool_rows"][0]


def test_stream_rows_carry_thinking_in_order(tmp_path):
    """Spec 100's thinking rides the stream too (``kind: "thinking"``) so the
    stream path can place it where it happened; ``thinking`` (the
    ``after_tool``-indexed list) is unchanged. Consecutive thinking rows merge
    into one stream row exactly as they merge into one thinking block."""
    p = tmp_path / "think.jsonl"
    _write_transcript(p, [
        {"content": "Look", "chunk_type": "thinking", "timestamp": "2026-10-08T12:00:00+00:00",
         "metadata": {"delta": True}},
        {"content": " around", "chunk_type": "thinking", "timestamp": "2026-10-08T12:00:01+00:00",
         "metadata": {"delta": True}},
        {"content": "[Using tool: Glob]", "chunk_type": "tool_activity", "timestamp": "2026-10-08T12:00:02+00:00"},
        {"content": "Found them.", "chunk_type": "response", "timestamp": "2026-10-08T12:00:03+00:00"},
        {"content": "Second thought.", "chunk_type": "thinking", "timestamp": "2026-10-08T12:00:04+00:00"},
        {"content": "Final.", "chunk_type": "response", "timestamp": "2026-10-08T12:00:05+00:00"},
    ])
    (turn,) = read_sub_agent_summary(str(p))
    assert turn["thinking"] == [
        {"content": "Look around", "after_tool": 0},
        {"content": "Second thought.", "after_tool": 1},
    ]
    stream = turn["stream_rows"]
    assert [r["kind"] for r in stream] == ["thinking", "tool", "message", "thinking", "message"]
    assert stream[0] == {"kind": "thinking", "content": "Look around", "timestamp": "2026-10-08T12:00:00+00:00"}
    assert stream[3]["content"] == "Second thought."


# ---------------------------------------------------------------------------
# 2026-12-15 session bleed: two sessions run the same worker at once and both
# append to the one per-(project, handle) transcript. Every row carries its own
# dispatch_id, so a turn is the rows stamped with ITS id, never "everything
# since the previous boundary".
# ---------------------------------------------------------------------------

def _msg(text, ts, dispatch_id=None):
    row = {"content": text, "chunk_type": "response", "timestamp": ts}
    if dispatch_id is not None:
        row["dispatch_id"] = dispatch_id
    return row


def _texts(turn):
    return [r["content"] for r in turn["stream_rows"] if r["kind"] == "message"]


def test_interleaved_dispatches_each_get_only_their_own_rows(tmp_path):
    p = tmp_path / "mixed.jsonl"
    _write_transcript(p, [
        _msg("a1", "2026-12-15T09:00:00+00:00", "sA:A"),
        _msg("b1", "2026-12-15T09:00:01+00:00", "sB:B"),
        _msg("a2", "2026-12-15T09:00:02+00:00", "sA:A"),
        _boundary_with_id("2026-12-15T09:00:03+00:00", "sA:A"),
        _msg("b2", "2026-12-15T09:00:04+00:00", "sB:B"),
        _boundary_with_id("2026-12-15T09:00:05+00:00", "sB:B"),
    ])
    turns = read_sub_agent_summary(str(p), include_in_flight=True)
    assert [t["dispatch_id"] for t in turns] == ["sA:A", "sB:B"]
    assert _texts(turns[0]) == ["a1", "a2"]
    assert _texts(turns[1]) == ["b1", "b2"]
    assert turns[0]["response"] == "a2" and turns[1]["response"] == "b2"
    assert not any(t.get("in_flight") for t in turns)


def test_two_open_dispatches_are_two_in_flight_turns(tmp_path):
    p = tmp_path / "two_open.jsonl"
    _write_transcript(p, [
        _msg("done", "2026-12-15T08:59:00+00:00", "sC:C"),
        _boundary_with_id("2026-12-15T08:59:01+00:00", "sC:C"),
        _msg("a1", "2026-12-15T09:00:00+00:00", "sA:A"),
        _msg("b1", "2026-12-15T09:00:01+00:00", "sB:B"),
        _msg("a2", "2026-12-15T09:00:02+00:00", "sA:A"),
    ])
    turns = read_sub_agent_summary(str(p), include_in_flight=True)
    by_id = {t["dispatch_id"]: t for t in turns}
    assert set(by_id) == {"sC:C", "sA:A", "sB:B"}
    assert by_id["sA:A"]["in_flight"] is True and _texts(by_id["sA:A"]) == ["a1", "a2"]
    assert by_id["sB:B"]["in_flight"] is True and _texts(by_id["sB:B"]) == ["b1"]
    assert "in_flight" not in by_id["sC:C"]
    # Without the flag, open turns are not returned (as before).
    assert [t["dispatch_id"] for t in read_sub_agent_summary(str(p))] == ["sC:C"]


def test_long_running_dispatch_keeps_rows_written_before_another_turn_closed(tmp_path):
    """The production shape: session A's long job starts, session B runs a
    short turn and closes it, A keeps going. A's early rows are A's."""
    p = tmp_path / "long.jsonl"
    _write_transcript(p, [
        _msg("video setup", "2026-12-15T09:04:34+00:00", "sA:770688a2"),
        _msg("short reply", "2026-12-15T09:12:58+00:00", "sB:297d8ef3"),
        _boundary_with_id("2026-12-15T09:13:52+00:00", "sB:297d8ef3"),
        _msg("video render", "2026-12-15T09:19:09+00:00", "sA:770688a2"),
    ])
    turns = read_sub_agent_summary(str(p), include_in_flight=True)
    by_id = {t["dispatch_id"]: t for t in turns}
    assert _texts(by_id["sB:297d8ef3"]) == ["short reply"]
    assert _texts(by_id["sA:770688a2"]) == ["video setup", "video render"]
    assert by_id["sA:770688a2"]["in_flight"] is True


def test_files_without_ids_split_by_position_exactly_as_before(tmp_path):
    """Legacy files (no ids anywhere) and pre-spec-100 files (ids on the
    boundaries only) keep the positional rule: a boundary closes every row
    since the previous boundary; trailing rows are dropped."""
    rows = [
        _msg("r1", "2026-06-13T10:00:00+00:00"),
        _msg("r2", "2026-06-13T10:00:01+00:00"),
        _boundary("2026-06-13T10:00:02+00:00"),
        _boundary("2026-06-13T10:00:03+00:00"),
        _msg("r3", "2026-06-13T10:00:04+00:00"),
        _boundary("2026-06-13T10:00:05+00:00"),
        _msg("trailing", "2026-06-13T10:00:06+00:00"),
    ]
    p = tmp_path / "noids.jsonl"
    _write_transcript(p, rows)
    for flag in (False, True):
        turns = read_sub_agent_summary(str(p), include_in_flight=flag)
        assert [_texts(t) for t in turns] == [["r1", "r2"], [], ["r3"]]
        assert [t["dispatch_id"] for t in turns] == [None, None, None]

    stamped = [dict(r) for r in rows]
    for r, did in zip([r for r in stamped if r["chunk_type"] == "turn_complete"],
                      ["s:1", "s:2", "s:3"]):
        r["dispatch_id"] = did
    p2 = tmp_path / "boundary_ids_only.jsonl"
    _write_transcript(p2, stamped)
    turns = read_sub_agent_summary(str(p2), include_in_flight=True)
    assert [_texts(t) for t in turns] == [["r1", "r2"], [], ["r3"]]
    assert [t["dispatch_id"] for t in turns] == ["s:1", "s:2", "s:3"]


def test_unstamped_rows_wait_for_a_boundary_that_closes_no_stamped_rows(tmp_path):
    """An unstamped row between stamped rows (a self-initiated turn of
    another session) is not pulled into the stamped turn; the next boundary
    with no stamped rows of its own (here the self turn's unstamped one)
    closes it, by position as before."""
    p = tmp_path / "self_turn.jsonl"
    _write_transcript(p, [
        _msg("a1", "2026-12-15T09:00:00+00:00", "sA:A"),
        _msg("self1", "2026-12-15T09:00:01+00:00"),
        _msg("a2", "2026-12-15T09:00:02+00:00", "sA:A"),
        _boundary_with_id("2026-12-15T09:00:03+00:00", "sA:A"),
        _boundary("2026-12-15T09:00:04+00:00"),
    ])
    turns = read_sub_agent_summary(str(p), include_in_flight=True)
    assert [(t["dispatch_id"], _texts(t)) for t in turns] == [
        ("sA:A", ["a1", "a2"]), (None, ["self1"])]


def test_turns_are_ordered_by_where_they_end(tmp_path):
    """A turn that never got a boundary sits where its last row is, not
    after every closed turn: callers that count turns "since" an anchor
    (the memory reminder) must not see a long-dead turn as the newest."""
    p = tmp_path / "order.jsonl"
    _write_transcript(p, [
        _msg("dead", "2026-12-15T09:00:00+00:00", "sA:DEAD"),
        _msg("b", "2026-12-15T09:00:01+00:00", "sB:B"),
        _boundary_with_id("2026-12-15T09:00:02+00:00", "sB:B"),
        _msg("live", "2026-12-15T09:00:03+00:00", "sC:LIVE"),
    ])
    turns = read_sub_agent_summary(str(p), include_in_flight=True)
    assert [t["dispatch_id"] for t in turns] == ["sA:DEAD", "sB:B", "sC:LIVE"]
