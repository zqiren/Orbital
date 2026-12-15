# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for `_interleave_sub_agent_summaries` (the /chat display transform).

Contract (TASK-dispatch-id-pairing, replacing TASK-subagent-last-message-display's
positional pairing):

- Sub-agent transcripts are PERSISTENT per-(workspace, handle) JSONL files that
  span many chat sessions. The old contract paired "the i-th message_routed
  marker in the CURRENT session's messages" with "the i-th turn-slice in the
  WHOLE transcript file" — correct only for the transcript's very FIRST
  session; any later session mispaired against stale early turns.
- The new contract is an explicit identity join: each message_routed marker
  carries ``_meta.dispatch_id`` + ``_meta.transcript_path`` (stamped at
  dispatch time — see LifecycleObserver.on_message_routed / SubAgentManager.
  send()). Each transcript turn carries the ``dispatch_id`` of the boundary
  row that closed it (read_sub_agent_summary). The renderer looks up the
  slice whose ``dispatch_id`` matches the marker's — no counting, no session
  scope needed.
- A slice WITH a response → a full `source="sub_agent"` bubble.
- A slice with NO response (errored / interrupted / tool-only) → NO synthetic
  bubble; the existing terminal-marker one-liner stands. NEVER alias another
  turn's text in.
- No match (id not found / turn still in flight / no `_meta` at all — a
  legacy pre-migration marker) → NO bubble. Marker text is untouched either
  way; there is no positional or timestamp fallback.
- Join hygiene / idempotent join: TWO markers carrying the SAME dispatch_id
  (e.g. the known pre-existing @mention double-marker — send()'s internal
  "management_agent"-flavored marker plus the API route's own
  "user_mention"-flavored marker for the same physical turn) must render
  exactly ONE bubble, at the FIRST marker carrying that id. The renderer is
  not a second copy-machine for a turn just because two markers point at
  it — later markers with an already-rendered id fall back to their plain
  one-liner.
- Display-only: never mutates/persists; missing transcript is a no-op.

The prose-parsing regex (``_SUB_AGENT_DISPATCH_RE``) is kept in
``agent_os/api/routes/agents_v2.py`` only because the (separate) legacy-data
migration script imports its shape to backfill dispatch_ids into old
transcripts. This module's runtime path no longer uses it at all.
"""

from __future__ import annotations

import json

from agent_os.api.routes.agents_v2 import _interleave_sub_agent_summaries


def _write_transcript(path, entries):
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


def _boundary(ts, dispatch_id=None):
    row = {"source": "claude-code", "content": "", "chunk_type": "turn_complete", "timestamp": ts}
    if dispatch_id is not None:
        row["dispatch_id"] = dispatch_id
    return row


def _routed(handle, preview, path, ts, *, dispatch_id=None, user=False, session_id=None):
    """Build a message_routed marker. When ``dispatch_id`` is given, the
    marker carries the structured ``_meta`` the renderer joins against —
    exactly what LifecycleObserver.on_message_routed now stamps. Omitting it
    reproduces a legacy (pre-migration) marker that has no ``_meta`` at all."""
    if user:
        content = f'[Sub-agent] User sent @{handle}: "{preview}". Transcript: {path}'
    else:
        content = f'[Sub-agent] Message sent to {handle}: "{preview}". Transcript: {path}'
    row = {"role": "system", "content": content, "source": "daemon", "timestamp": ts}
    if session_id is not None:
        row["session_id"] = session_id
    if dispatch_id is not None:
        row["_meta"] = {"dispatch_id": dispatch_id, "handle": handle, "transcript_path": str(path)}
    return row


def _subs(out):
    return [m for m in out if m.get("source") == "sub_agent"]


# ---------------------------------------------------------------------------
# The production bug this task fixes: a transcript spans many chat sessions;
# a LATER session's marker must pair with ITS OWN turn, not the file's i-th.
# ---------------------------------------------------------------------------

def test_later_session_marker_pairs_by_id_not_by_position(tmp_path):
    """Reproduces the production shape: turns 1-2 (dispatch_ids A1/A2) belong
    to an EARLIER chat session and are not present in the current message
    list at all — only turn 3 (dispatch_id B1) was dispatched from the
    session being rendered now. Under the old positional code this would
    pair the session's lone marker (index 0 within ITS OWN message list)
    with slices[0] == turn 1 (A1's text) — a weeks-stale turn. The id join
    must select turn 3 regardless of its position in the file."""
    transcript = tmp_path / "claude-code" / "2f1d5b86.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        {"content": "turn one text (old session)", "chunk_type": "response",
         "timestamp": "2026-06-29T10:00:00+00:00"},
        _boundary("2026-06-29T10:00:01+00:00", "sessOLD1:aaaaaaaa"),
        {"content": "turn two text (old session)", "chunk_type": "response",
         "timestamp": "2026-06-30T10:00:00+00:00"},
        _boundary("2026-06-30T10:00:01+00:00", "sessOLD1:bbbbbbbb"),
        {"content": "turn three text (THIS session)", "chunk_type": "response",
         "timestamp": "2026-07-13T10:00:00+00:00"},
        _boundary("2026-07-13T10:00:01+00:00", "sessNEW:cccccccc"),
    ])
    # The LATER session's message list contains only ITS OWN marker — the
    # earlier session's markers live in a different session JSONL entirely.
    messages = [
        _routed("claude-code", "do turn three", transcript, "2026-07-13T09:59:00+00:00",
                dispatch_id="sessNEW:cccccccc", session_id="sessNEW"),
    ]
    out = _interleave_sub_agent_summaries(messages)
    subs = _subs(out)
    assert len(subs) == 1
    assert subs[0]["content"] == "turn three text (THIS session)"
    assert subs[0]["content"] != "turn one text (old session)"   # the old bug


# ---------------------------------------------------------------------------
# Single dispatch — bubble injected after the message_routed marker
# ---------------------------------------------------------------------------

def test_injects_bubble_after_message_routed_marker(tmp_path):
    transcript = tmp_path / "claude-code" / "run1.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        {"content": "[Using tool: Bash]", "chunk_type": "tool_activity", "timestamp": "2026-06-13T12:00:00+00:00"},
        {"content": "listed files", "chunk_type": "response", "timestamp": "2026-06-13T12:00:01+00:00"},
        _boundary("2026-06-13T12:00:02+00:00", "sess_x:d1"),
    ])
    messages = [
        {"role": "user", "content": "list files", "timestamp": "2026-06-13T11:59:00+00:00"},
        _routed("claude-code", "list files", transcript, "2026-06-13T11:59:30+00:00",
                dispatch_id="sess_x:d1", session_id="sess_x"),
    ]
    out = _interleave_sub_agent_summaries(messages)
    subs = _subs(out)
    assert len(subs) == 1
    inj = subs[0]
    assert inj["sub_agent_handle"] == "claude-code"
    assert inj["content"] == "listed files"
    assert [r["name"] for r in inj["sub_agent_tool_rows"]] == ["Bash"]
    assert inj["session_id"] == "sess_x"          # inherits the marker's session
    # Injected immediately AFTER the marker (index 2, right after the routed marker at 1).
    assert out.index(inj) == 2


def test_anchor_matches_user_mention_variant_too(tmp_path):
    """The renderer no longer regex-parses marker text at all — it only
    looks at ``_meta`` — so the human-readable prose variant (management vs.
    direct @mention) is irrelevant to pairing. Confirms the id join doesn't
    accidentally depend on the content string's shape."""
    transcript = tmp_path / "run.jsonl"
    _write_transcript(transcript, [
        {"content": "did the thing", "chunk_type": "response", "timestamp": "2026-06-13T12:00:01+00:00"},
        _boundary("2026-06-13T12:00:02+00:00", "d1"),
    ])
    messages = [_routed("claude-code", "do the thing", transcript, "2026-06-13T11:59:30+00:00",
                        dispatch_id="d1", user=True)]
    out = _interleave_sub_agent_summaries(messages)
    subs = _subs(out)
    assert len(subs) == 1
    assert subs[0]["content"] == "did the thing"


# ---------------------------------------------------------------------------
# Multi-turn — one bubble per dispatch, each its own content (no aliasing)
# ---------------------------------------------------------------------------

def test_two_successful_dispatches_render_two_distinct_bubbles(tmp_path):
    """The adversarial-recheck happy path: @handle X … later @handle Y →
    two bubbles, each with its own turn's text, joined by distinct ids."""
    transcript = tmp_path / "claude-code" / "run.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        {"content": "created hello.txt", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
        _boundary("2026-06-13T10:00:02+00:00", "d1"),
        {"content": "created bye.txt", "chunk_type": "response", "timestamp": "2026-06-13T10:01:01+00:00"},
        _boundary("2026-06-13T10:01:02+00:00", "d2"),
    ])
    messages = [
        _routed("claude-code", "create hello.txt", transcript, "2026-06-13T10:00:00+00:00", dispatch_id="d1"),
        _routed("claude-code", "now create bye.txt", transcript, "2026-06-13T10:01:00+00:00", dispatch_id="d2"),
    ]
    out = _interleave_sub_agent_summaries(messages)
    subs = _subs(out)
    assert len(subs) == 2
    assert subs[0]["content"] == "created hello.txt"
    assert subs[1]["content"] == "created bye.txt"
    assert subs[0]["content"] != subs[1]["content"]   # NO aliasing


def test_R5_errored_second_turn_degrades_no_aliased_bubble(tmp_path):
    """Two dispatches; turn 2 errored (no final response). Turn 1 → full bubble.
    Turn 2 → NO synthetic bubble (honest one-liner from the existing terminal
    marker stands); turn-1 text is NOT aliased into a second bubble."""
    transcript = tmp_path / "claude-code" / "run.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        {"content": "TURN-1 done", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
        _boundary("2026-06-13T10:00:02+00:00", "d1"),
        {"content": "[Using tool: Bash]", "chunk_type": "tool_activity", "timestamp": "2026-06-13T10:01:01+00:00"},
        {"content": "boom", "chunk_type": "error", "timestamp": "2026-06-13T10:01:02+00:00"},
        _boundary("2026-06-13T10:01:03+00:00", "d2"),
    ])
    messages = [
        _routed("claude-code", "do X", transcript, "2026-06-13T10:00:00+00:00", dispatch_id="d1"),
        {"role": "system",
         "content": "[Sub-agent] claude-code completed. Summary: TURN-1 done. Transcript: " + str(transcript),
         "source": "daemon", "timestamp": "2026-06-13T10:00:03+00:00"},
        _routed("claude-code", "now fix Y", transcript, "2026-06-13T10:01:00+00:00", dispatch_id="d2"),
        {"role": "system",
         "content": "[Sub-agent] claude-code stopped with error: boom. Transcript: " + str(transcript),
         "source": "daemon", "timestamp": "2026-06-13T10:01:04+00:00"},
    ]
    out = _interleave_sub_agent_summaries(messages)
    subs = _subs(out)
    assert len(subs) == 1                              # only turn 1 gets a bubble
    assert subs[0]["content"] == "TURN-1 done"
    # The errored terminal one-liner is preserved untouched in the stream.
    assert any("stopped with error" in (m.get("content") or "") for m in out)


def test_inflight_trailing_dispatch_gets_no_bubble(tmp_path):
    """Two message_routed markers but only one completed turn (2nd in-flight,
    its dispatch_id has no boundary yet) → one bubble for the first; the
    trailing dispatch waits for the next reload."""
    transcript = tmp_path / "claude-code" / "run.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        {"content": "first done", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
        _boundary("2026-06-13T10:00:02+00:00", "d1"),
        # 2nd dispatch (d2) dispatched but still running — content, no closing boundary
        {"content": "working on it", "chunk_type": "response", "timestamp": "2026-06-13T10:01:01+00:00"},
    ])
    messages = [
        _routed("claude-code", "do X", transcript, "2026-06-13T10:00:00+00:00", dispatch_id="d1"),
        _routed("claude-code", "do Y", transcript, "2026-06-13T10:01:00+00:00", dispatch_id="d2"),
    ]
    out = _interleave_sub_agent_summaries(messages)
    subs = _subs(out)
    assert len(subs) == 1
    assert subs[0]["content"] == "first done"


# ---------------------------------------------------------------------------
# Isolation / robustness — no-op cases (display-only, best-effort)
# ---------------------------------------------------------------------------

def test_noop_when_transcript_missing():
    messages = [
        _routed("claude-code", "hi", "/nope/missing.jsonl", "2026-06-13T11:59:30+00:00", dispatch_id="d1"),
    ]
    out = _interleave_sub_agent_summaries(messages)
    assert out == messages          # unchanged — best-effort, no crash, no injection


def test_ignores_non_sub_agent_system_messages():
    messages = [
        {"role": "system", "content": "Repetitive action detected.", "source": "daemon",
         "timestamp": "2026-06-13T11:59:30+00:00"},
        {"role": "assistant", "content": "hi", "source": "management", "timestamp": "2026-06-13T11:59:31+00:00"},
    ]
    out = _interleave_sub_agent_summaries(messages)
    assert out == messages


def test_legacy_marker_with_no_meta_gets_no_bubble(tmp_path):
    """A pre-migration marker (written before this task shipped) has no
    ``_meta`` at all. Contract: no bubble, one-line marker untouched — there
    is deliberately NO positional or timestamp fallback. (A separate,
    later migration script backfills ids into old transcripts; until then
    these markers just show their one-liner.)"""
    transcript = tmp_path / "claude-code" / "run.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        {"content": "some response", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
        _boundary("2026-06-13T10:00:02+00:00"),  # legacy boundary, no dispatch_id either
    ])
    messages = [
        _routed("claude-code", "do X", transcript, "2026-06-13T10:00:00+00:00"),  # no dispatch_id -> no _meta
    ]
    out = _interleave_sub_agent_summaries(messages)
    assert _subs(out) == []
    assert out == messages   # untouched


def test_dispatch_id_not_found_in_slices_gets_no_bubble(tmp_path):
    """A marker carries a well-formed _meta, but no turn in the transcript
    closed with that id (e.g. the id was for a turn that never completed
    and the process died) → no bubble, no crash."""
    transcript = tmp_path / "run.jsonl"
    _write_transcript(transcript, [
        {"content": "other turn", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
        _boundary("2026-06-13T10:00:02+00:00", "d-other"),
    ])
    messages = [
        _routed("claude-code", "do X", transcript, "2026-06-13T10:00:00+00:00", dispatch_id="d-missing"),
    ]
    out = _interleave_sub_agent_summaries(messages)
    assert _subs(out) == []


def test_skipped_middle_turn_does_not_confuse_id_lookup(tmp_path):
    """A skipped (errored/empty) turn in the MIDDLE must not affect later
    dispatches: dispatch 3 (id d3) still pairs with turn 3, regardless of
    turn 2 being empty. The id join makes this trivially correct — no index
    to shift — but it's worth pinning as a regression."""
    t = tmp_path / "claude-code" / "run.jsonl"
    t.parent.mkdir(parents=True)
    _write_transcript(t, [
        {"content": "TURN-1 ok", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
        _boundary("2026-06-13T10:00:02+00:00", "d1"),
        # turn 2 errored: tool + error, NO response chunk
        {"content": "[Using tool: Bash]", "chunk_type": "tool_activity", "timestamp": "2026-06-13T10:01:01+00:00"},
        {"content": "boom", "chunk_type": "error", "timestamp": "2026-06-13T10:01:02+00:00"},
        _boundary("2026-06-13T10:01:03+00:00", "d2"),
        {"content": "TURN-3 ok", "chunk_type": "response", "timestamp": "2026-06-13T10:02:01+00:00"},
        _boundary("2026-06-13T10:02:02+00:00", "d3"),
    ])
    messages = [
        _routed("claude-code", "do 1", t, "2026-06-13T10:00:00+00:00", dispatch_id="d1"),
        _routed("claude-code", "do 2", t, "2026-06-13T10:01:00+00:00", dispatch_id="d2"),
        _routed("claude-code", "do 3", t, "2026-06-13T10:02:00+00:00", dispatch_id="d3"),
    ]
    subs = _subs(_interleave_sub_agent_summaries(messages))
    assert [s["content"] for s in subs] == ["TURN-1 ok", "TURN-3 ok"]  # turn 3 ↔ dispatch 3


def test_two_distinct_transcript_paths_have_isolated_ids(tmp_path):
    """One management session can dispatch to multiple handles (@frontend,
    @backend). The SAME dispatch_id string reused across two different
    transcript paths must not cross-wire — each path's slices are looked up
    (and matched) independently, scoped by transcript_path first."""
    txA = tmp_path / "agentA" / "run.jsonl"; txA.parent.mkdir(parents=True)
    txB = tmp_path / "agentB" / "run.jsonl"; txB.parent.mkdir(parents=True)
    _write_transcript(txA, [
        {"content": "A-done", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
        _boundary("2026-06-13T10:00:02+00:00", "SAMEID"),
    ])
    _write_transcript(txB, [
        {"content": "B-done", "chunk_type": "response", "timestamp": "2026-06-13T10:01:01+00:00"},
        _boundary("2026-06-13T10:01:02+00:00", "SAMEID"),
    ])
    messages = [
        _routed("agentA", "do A", txA, "2026-06-13T10:00:00+00:00", dispatch_id="SAMEID"),
        _routed("agentB", "do B", txB, "2026-06-13T10:01:00+00:00", dispatch_id="SAMEID"),
    ]
    subs = _subs(_interleave_sub_agent_summaries(messages))
    assert len(subs) == 2
    assert {s["sub_agent_handle"]: s["content"] for s in subs} == {"agentA": "A-done", "agentB": "B-done"}


def test_two_markers_with_same_dispatch_id_render_exactly_one_bubble(tmp_path):
    """Join hygiene: the known pre-existing @mention double-marker (send()'s
    internal 'management_agent' marker + the API route's own 'user_mention'
    marker for the SAME physical dispatch) both carry the identical
    dispatch_id. The renderer must not turn one turn into two bubbles — only
    the FIRST marker gets the bubble; the second renders as its plain
    one-liner (still present in ``out``, just with no sub_agent message
    following it)."""
    transcript = tmp_path / "claude-code" / "run.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        {"content": "the one true response", "chunk_type": "response", "timestamp": "2026-06-13T10:00:01+00:00"},
        _boundary("2026-06-13T10:00:02+00:00", "dupe-id"),
    ])
    messages = [
        _routed("claude-code", "do X", transcript, "2026-06-13T10:00:00+00:00",
                dispatch_id="dupe-id"),
        _routed("claude-code", "do X", transcript, "2026-06-13T10:00:00+00:00",
                dispatch_id="dupe-id", user=True),
    ]
    out = _interleave_sub_agent_summaries(messages)
    subs = _subs(out)
    assert len(subs) == 1
    assert subs[0]["content"] == "the one true response"
    # The bubble is attached right after the FIRST marker (index 1, since the
    # first marker sits at index 0); the second marker (now at index 2) is
    # followed by nothing.
    assert out.index(subs[0]) == 1
    assert out[-1] is messages[-1]   # the second marker's one-liner stands alone


def test_race_recovered_transcript_renders_correctly_end_to_end(tmp_path):
    """End-to-end confirmation of the FIFO write-side fix's effect on
    rendering (Important review finding): given a transcript where the FIFO
    fix correctly stamped the aborted (cancelled) turn with dispatch A's id
    (no response — a stopped turn produces no completion summary) and the
    real turn with dispatch B's id (the real response), marker A gets no
    bubble and marker B gets the real turn's bubble — no aliasing,
    regardless of the rapid-redispatch race that produced this data."""
    transcript = tmp_path / "claude-code" / "run.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        # Aborted turn: cancelled before producing a response chunk.
        _boundary("2026-06-13T10:00:01+00:00", "idA"),
        {"content": "the real response", "chunk_type": "response", "timestamp": "2026-06-13T10:00:02+00:00"},
        _boundary("2026-06-13T10:00:03+00:00", "idB"),
    ])
    messages = [
        _routed("claude-code", "first (raced) dispatch", transcript, "2026-06-13T10:00:00+00:00", dispatch_id="idA"),
        _routed("claude-code", "second dispatch", transcript, "2026-06-13T10:00:00+00:00", dispatch_id="idB"),
    ]
    out = _interleave_sub_agent_summaries(messages)
    subs = _subs(out)
    assert len(subs) == 1
    assert subs[0]["content"] == "the real response"
    assert subs[0]["sub_agent_handle"] == "claude-code"


def test_started_marker_is_not_an_anchor(tmp_path):
    """Regression guard: the (now-dead) started marker must NOT trigger a
    bubble — it carries no ``_meta`` (LifecycleObserver.on_started never
    stamps one), so it's excluded by the same "no _meta -> no bubble" rule."""
    transcript = tmp_path / "run.jsonl"
    _write_transcript(transcript, [
        {"content": "x", "chunk_type": "response", "timestamp": "2026-06-13T12:00:01+00:00"},
        _boundary("2026-06-13T12:00:02+00:00", "d1"),
    ])
    messages = [
        {"role": "system",
         "content": f"[Sub-agent] claude-code started (initiated by: management_agent). Transcript: {transcript}",
         "source": "daemon", "timestamp": "2026-06-13T11:59:30+00:00"},
    ]
    out = _interleave_sub_agent_summaries(messages)
    assert _subs(out) == []         # started marker alone injects nothing


# ---------------------------------------------------------------------------
# Spec 104: the synthetic row carries the turn's ordered stream
# (``sub_agent_stream``) so the chat can render the intermediate messages
# after a reload / switch / turn completion. Additive, display-only.
# ---------------------------------------------------------------------------

def _stream_transcript(tmp_path):
    transcript = tmp_path / "claude-code" / "stream.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        {"content": "[Using tool: Bash]", "chunk_type": "tool_activity", "timestamp": "2026-10-08T12:00:00+00:00"},
        {"content": "Listed the files; now writing.", "chunk_type": "response", "timestamp": "2026-10-08T12:00:01+00:00"},
        {"content": "[Using tool: Write]", "chunk_type": "tool_activity", "timestamp": "2026-10-08T12:00:02+00:00"},
        {"content": "Wrote it.", "chunk_type": "response", "timestamp": "2026-10-08T12:00:03+00:00"},
        _boundary("2026-10-08T12:00:04+00:00", "sess_s:d1"),
    ])
    return transcript


def test_injected_row_carries_the_ordered_stream_with_intermediate_text(tmp_path):
    transcript = _stream_transcript(tmp_path)
    messages = [
        {"role": "user", "content": "do it", "timestamp": "2026-10-08T11:59:00+00:00"},
        _routed("claude-code", "do it", transcript, "2026-10-08T11:59:30+00:00",
                dispatch_id="sess_s:d1", session_id="sess_s"),
    ]
    out = _interleave_sub_agent_summaries(messages)
    (inj,) = _subs(out)
    # Existing shape untouched.
    assert inj["content"] == "Wrote it."
    assert [r["name"] for r in inj["sub_agent_tool_rows"]] == ["Bash", "Write"]
    # The stream: intermediate text present, in transcript order.
    stream = inj["sub_agent_stream"]
    assert [r["kind"] for r in stream] == ["tool", "message", "tool", "message"]
    assert stream[1]["content"] == "Listed the files; now writing."
    assert stream[3]["content"] == "Wrote it."
    assert stream[0]["name"] == "Bash" and stream[2]["name"] == "Write"


def test_stream_is_display_only_and_touches_nothing_else(tmp_path):
    """Dual-stream isolation (TASK Task 6): the stream rides only the synthetic
    row. The marker and every other input row pass through unchanged (no
    field added, no mutation), and the transcript on disk is not rewritten."""
    transcript = _stream_transcript(tmp_path)
    before_bytes = transcript.read_bytes()
    marker = _routed("claude-code", "do it", transcript, "2026-10-08T11:59:30+00:00",
                     dispatch_id="sess_s:d1", session_id="sess_s")
    user = {"role": "user", "content": "do it", "timestamp": "2026-10-08T11:59:00+00:00"}
    marker_snapshot = json.loads(json.dumps(marker))
    user_snapshot = dict(user)
    messages = [user, marker]
    out = _interleave_sub_agent_summaries(messages)
    assert transcript.read_bytes() == before_bytes
    assert marker == marker_snapshot
    assert user == user_snapshot
    assert "sub_agent_stream" not in marker and "sub_agent_stream" not in user
    assert [m for m in out if m.get("source") != "sub_agent"] == [user, marker]
    assert all("sub_agent_stream" not in m for m in out if m.get("source") != "sub_agent")


def test_still_exactly_one_sub_agent_row_per_dispatch_with_stream(tmp_path):
    """The stream rides the ONE existing synthetic row — never one row per
    intermediate message — so pagination and the per-dispatch join hold."""
    transcript = _stream_transcript(tmp_path)
    messages = [
        _routed("claude-code", "do it", transcript, "2026-10-08T11:59:30+00:00",
                dispatch_id="sess_s:d1", session_id="sess_s"),
        # The @mention double-marker for the same physical dispatch.
        _routed("claude-code", "do it", transcript, "2026-10-08T11:59:31+00:00",
                dispatch_id="sess_s:d1", session_id="sess_s", user=True),
    ]
    out = _interleave_sub_agent_summaries(messages)
    subs = _subs(out)
    assert len(subs) == 1
    assert len(out) == 3
    assert len([r for r in subs[0]["sub_agent_stream"] if r["kind"] == "message"]) == 2


def test_in_flight_turn_with_only_text_so_far_renders_its_stream(tmp_path):
    """A reload mid-run, before the first tool call: the worker has said
    something, and the live view showed it. The in-flight row now carries it
    in the stream (content stays "" — the partial text is not the answer)."""
    transcript = tmp_path / "claude-code" / "flight.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        {"content": "Starting with a listing.", "chunk_type": "response",
         "timestamp": "2026-10-08T12:00:00+00:00", "dispatch_id": "sess_f:d1"},
    ])
    messages = [
        _routed("claude-code", "go", transcript, "2026-10-08T11:59:30+00:00",
                dispatch_id="sess_f:d1", session_id="sess_f"),
    ]
    out = _interleave_sub_agent_summaries(messages)
    (inj,) = _subs(out)
    assert inj["sub_agent_in_flight"] is True
    assert inj["content"] == ""
    assert inj["sub_agent_stream"] == [
        {"kind": "message", "content": "Starting with a listing.", "timestamp": "2026-10-08T12:00:00+00:00"},
    ]


# ---------------------------------------------------------------------------
# Steering (2026-12-01): a message taken into a running turn cuts that turn's
# display at the message's time, so the reply sits below the question.
# ---------------------------------------------------------------------------

def _terminal(handle, ts, kind="completed", summary="done"):
    return {"role": "system", "source": "daemon", "timestamp": ts,
            "content": f"[Sub-agent] {handle} {kind}. Summary: {summary}",
            "_meta": {"event": "sub_agent_terminal", "kind": kind}}


def _steered_transcript(tmp_path, *, close=True):
    transcript = tmp_path / "claude-code" / "steer.jsonl"
    transcript.parent.mkdir(parents=True)
    rows = [
        {"content": "[Using tool: Bash]", "chunk_type": "tool_activity",
         "timestamp": "2026-12-01T05:53:20+00:00", "dispatch_id": "d1"},
        {"content": "sleeping now", "chunk_type": "response",
         "timestamp": "2026-12-01T05:53:30+00:00", "dispatch_id": "d1"},
        {"content": "[Using tool: Read]", "chunk_type": "tool_activity",
         "timestamp": "2026-12-01T05:54:00+00:00", "dispatch_id": "d1"},
        {"content": "Yes, you can drag it now", "chunk_type": "response",
         "timestamp": "2026-12-01T05:54:20+00:00", "dispatch_id": "d1"},
    ]
    if close:
        rows.append(_boundary("2026-12-01T05:54:25+00:00", "d1"))
    _write_transcript(transcript, rows)
    return transcript


def _steer_messages(transcript, *, stamped=True, close=True):
    steered = {"role": "user", "target": "claude-code",
               "content": "can we allow user to drag?",
               "timestamp": "2026-12-01T05:53:55+00:00"}
    if stamped:
        steered["_meta"] = {"steered_into": "d1"}
    messages = [
        {"role": "user", "target": "claude-code", "content": "make the band",
         "timestamp": "2026-12-01T05:53:10+00:00"},
        _routed("claude-code", "make the band", transcript,
                "2026-12-01T05:53:11+00:00", dispatch_id="d1", session_id="s1"),
        steered,
    ]
    if close:
        messages.append(_terminal("claude-code", "2026-12-01T05:54:25+00:00"))
    return messages


def _shape(out):
    return [(m.get("role"), m.get("source") == "sub_agent", m.get("content")) for m in out]


def test_steered_row_cuts_its_dispatch_turn(tmp_path):
    transcript = _steered_transcript(tmp_path)
    out = _interleave_sub_agent_summaries(_steer_messages(transcript))
    assert _shape(out)[:5] == [
        ("user", False, "make the band"),
        ("system", False, out[1]["content"]),
        ("assistant", True, "sleeping now"),                 # first piece
        ("user", False, "can we allow user to drag?"),
        ("assistant", True, "Yes, you can drag it now"),     # reply below it
    ]
    first, second = _subs(out)
    assert [r["name"] for r in first["sub_agent_tool_rows"]] == ["Bash"]
    assert [r["name"] for r in second["sub_agent_tool_rows"]] == ["Read"]
    assert [r["kind"] for r in first["sub_agent_stream"]] == ["tool", "message"]
    assert [r["kind"] for r in second["sub_agent_stream"]] == ["tool", "message"]
    assert first["timestamp"] == "2026-12-01T05:53:11+00:00"
    assert second["timestamp"] == "2026-12-01T05:53:55+00:00"  # the steered row's
    assert second["sub_agent_handle"] == "claude-code"
    assert second["session_id"] == "s1"
    assert out[-1]["content"].startswith("[Sub-agent] claude-code completed")


def test_legacy_steered_row_without_meta_is_cut_the_same(tmp_path):
    """Rows the 2026-11-26 build wrote carry no stamp: a target row inside an
    open dispatch, no marker of its own before the terminal row."""
    transcript = _steered_transcript(tmp_path)
    out = _interleave_sub_agent_summaries(_steer_messages(transcript, stamped=False))
    assert [c for _r, _s, c in _shape(out)][2:5] == [
        "sleeping now", "can we allow user to drag?", "Yes, you can drag it now"]


def test_in_flight_turn_is_cut_and_only_its_last_piece_runs(tmp_path):
    transcript = _steered_transcript(tmp_path, close=False)
    out = _interleave_sub_agent_summaries(_steer_messages(transcript, close=False))
    first, second = _subs(out)
    assert out.index(first) == 2 and out.index(second) == 4
    assert out[3]["content"] == "can we allow user to drag?"
    assert "sub_agent_in_flight" not in first
    assert first["content"] == "sleeping now"
    assert second["sub_agent_in_flight"] is True
    assert second["content"] == ""


def test_queued_row_with_its_own_later_marker_is_not_steered(tmp_path):
    """A message queued before rows were held was written at send time and
    sent after the turn: its own marker follows the terminal row."""
    transcript = _steered_transcript(tmp_path)
    messages = _steer_messages(transcript, stamped=False)
    messages.append(_routed("claude-code", "can we allow user to drag?", transcript,
                            "2026-12-01T05:54:26+00:00", dispatch_id="d2"))
    out = _interleave_sub_agent_summaries(messages)
    [only] = [m for m in _subs(out) if m["timestamp"].startswith("2026-12-01T05:53:11")]
    assert only["content"] == "Yes, you can drag it now"      # one piece, uncut
    assert out.index(only) == 2


def test_dropped_queue_row_is_not_steered(tmp_path):
    transcript = _steered_transcript(tmp_path)
    messages = _steer_messages(transcript, stamped=False)
    messages.insert(3, _terminal("claude-code", "2026-12-01T05:53:56+00:00",
                                 kind="queue_dropped", summary="stopped"))
    out = _interleave_sub_agent_summaries(messages)
    assert len(_subs(out)) == 1 and _subs(out)[0]["content"] == "Yes, you can drag it now"


# ---------------------------------------------------------------------------
# 2026-12-15 session bleed: two sessions of one project run the same worker
# at the same time; both append to one transcript. Each session's chat must
# show only its own dispatches' rows.
# ---------------------------------------------------------------------------

def _row(text, ts, dispatch_id, kind="response"):
    if kind == "tool":
        return {"content": f"[Using tool: {text}]", "chunk_type": "tool_activity",
                "timestamp": ts, "dispatch_id": dispatch_id}
    return {"content": text, "chunk_type": "response", "timestamp": ts,
            "dispatch_id": dispatch_id}


def _all_text(rows):
    """Every piece of transcript text a payload carries."""
    out = []
    for m in _subs(rows):
        out.append(m.get("content") or "")
        out += [r.get("content") or r.get("name") or "" for r in m.get("sub_agent_stream", [])]
        out += [r.get("name") or "" for r in m.get("sub_agent_tool_rows", [])]
        out += [b.get("content") or "" for b in m.get("sub_agent_thinking", [])]
    return out


def _two_session_transcript(tmp_path):
    """The 2026-12-15 shape: session X's long job (Xv) starts; session Y runs
    Y1 and closes it, then Y2 starts (no boundary yet); Xv keeps going."""
    transcript = tmp_path / "claude-code" / "b125953c.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        _row("Still setting up the film tools", "2026-12-15T09:04:34+00:00", "sX:Xv"),
        _row("XBash", "2026-12-15T09:05:00+00:00", "sX:Xv", kind="tool"),
        _row("Found the Settings page", "2026-12-15T09:11:13+00:00", "sX:Xv"),
        _row("YRead", "2026-12-15T09:12:58+00:00", "sY:Y1", kind="tool"),
        _row("Yes, but weekly", "2026-12-15T09:13:50+00:00", "sY:Y1"),
        _boundary("2026-12-15T09:13:52+00:00", "sY:Y1"),
        _row("YGrep", "2026-12-15T09:16:26+00:00", "sY:Y2", kind="tool"),
        _row("Rendering the cut", "2026-12-15T09:19:09+00:00", "sX:Xv"),
    ])
    return transcript


def test_two_sessions_on_one_transcript_never_show_each_others_rows(tmp_path):
    transcript = _two_session_transcript(tmp_path)
    y_messages = [
        _routed("claude-code", "outreach?", transcript, "2026-12-15T09:12:43+00:00",
                dispatch_id="sY:Y1", session_id="sY"),
        _terminal("claude-code", "2026-12-15T09:13:52+00:00"),
        _routed("claude-code", "follow up", transcript, "2026-12-15T09:16:20+00:00",
                dispatch_id="sY:Y2", session_id="sY"),
    ]
    x_messages = [
        _routed("claude-code", "product video", transcript, "2026-12-15T09:04:23+00:00",
                dispatch_id="sX:Xv", session_id="sX"),
    ]
    x_text = {"Still setting up the film tools", "XBash", "Found the Settings page",
              "Rendering the cut"}
    y_text = {"YRead", "Yes, but weekly", "YGrep"}

    y_out = _interleave_sub_agent_summaries(y_messages)
    y_done, y_live = _subs(y_out)
    assert y_done["content"] == "Yes, but weekly"
    assert [r["name"] for r in y_done["sub_agent_tool_rows"]] == ["YRead"]
    assert y_live["sub_agent_in_flight"] is True
    assert [r["name"] for r in y_live["sub_agent_tool_rows"]] == ["YGrep"]
    assert not x_text & set(_all_text(y_out))

    x_out = _interleave_sub_agent_summaries(x_messages)
    (x_live,) = _subs(x_out)
    assert x_live["sub_agent_in_flight"] is True
    assert [r["content"] for r in x_live["sub_agent_stream"] if r["kind"] == "message"] == [
        "Still setting up the film tools", "Found the Settings page", "Rendering the cut"]
    assert not y_text & set(_all_text(x_out))


def test_dispatch_ended_by_its_terminal_row_without_a_boundary_is_not_running(tmp_path):
    """A worker that died mid-turn writes a failed/error terminal row in its
    session but no boundary in the transcript. Its rows render as a finished
    run, never as a capsule spinning forever, even while another session's
    dispatch is the newest thing in the file."""
    transcript = tmp_path / "claude-code" / "crash.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        _row("DTool", "2026-12-15T09:00:00+00:00", "sD:D", kind="tool"),
        _row("half done", "2026-12-15T09:00:01+00:00", "sD:D"),
        _row("other session", "2026-12-15T09:00:05+00:00", "sE:E"),
    ])
    messages = [
        _routed("claude-code", "go", transcript, "2026-12-15T08:59:59+00:00",
                dispatch_id="sD:D", session_id="sD"),
        _terminal("claude-code", "2026-12-15T09:00:02+00:00", kind="error",
                  summary="stream ended without a completion signal"),
    ]
    out = _interleave_sub_agent_summaries(messages)
    assert not any(m.get("sub_agent_in_flight") for m in out)
    (sub,) = _subs(out)
    assert [r["name"] for r in sub["sub_agent_tool_rows"]] == ["DTool"]
    assert "other session" not in _all_text(out)


def test_open_dispatch_followed_by_a_newer_dispatch_in_its_session_is_not_running(tmp_path):
    """A turn lost without any row saying so (daemon killed mid-turn): once
    the session sends to that worker again, the old turn is over."""
    transcript = tmp_path / "claude-code" / "killed.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        _row("lost work", "2026-12-15T09:00:00+00:00", "sD:D1"),
        _row("new work", "2026-12-15T10:00:00+00:00", "sD:D2"),
    ])
    messages = [
        _routed("claude-code", "first", transcript, "2026-12-15T08:59:59+00:00",
                dispatch_id="sD:D1", session_id="sD"),
        _routed("claude-code", "second", transcript, "2026-12-15T09:59:59+00:00",
                dispatch_id="sD:D2", session_id="sD"),
    ]
    out = _interleave_sub_agent_summaries(messages)
    first, second = _subs(out)
    assert "sub_agent_in_flight" not in first
    assert first["content"] == "lost work"
    assert second["sub_agent_in_flight"] is True


def test_continued_or_dropped_terminal_rows_do_not_end_a_running_dispatch(tmp_path):
    transcript = tmp_path / "claude-code" / "cont.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_transcript(transcript, [
        _row("working", "2026-12-15T09:00:00+00:00", "sD:D"),
    ])
    messages = [
        _routed("claude-code", "go", transcript, "2026-12-15T08:59:59+00:00",
                dispatch_id="sD:D", session_id="sD"),
        _terminal("claude-code", "2026-12-15T09:00:01+00:00", kind="continued"),
        _terminal("claude-code", "2026-12-15T09:00:02+00:00", kind="queue_dropped"),
        _terminal("codex", "2026-12-15T09:00:03+00:00", kind="completed"),
    ]
    (sub,) = _subs(_interleave_sub_agent_summaries(messages))
    assert sub["sub_agent_in_flight"] is True
