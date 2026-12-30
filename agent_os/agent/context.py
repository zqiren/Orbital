# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Context window assembly for the management agent.

Owned by Component A. Builds the message list sent to the LLM on each iteration.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, replace
from datetime import datetime
from typing import NamedTuple

logger = logging.getLogger(__name__)

from agent_os.agent import memory_entries, topics
from agent_os.agent.project_paths import ProjectPaths
from agent_os.agent.prompt_builder import PromptContext
from agent_os.agent.token_utils import estimate_message_tokens, estimate_text_tokens
from agent_os.agent.workspace_files import WorkspaceFileManager
from agent_os.utils.text_io import read_text_lenient, read_text_lenient_raising


# Layer 1 workspace file keys (matching WorkspaceFileManager.FILE_NAMES)
# paired with their on-disk filenames, in the order they should appear
# in the context window. PROJECT_STATE.md goes last (spec 171 A5): the record
# turn rewrites it at every run's end, so in front it would move the prefix
# off the cache for the three stable files behind it. Every user of this
# tuple keys by filename, never by position.
_LAYER1_FILES: tuple[tuple[str, str], ...] = (
    ("decisions", "DECISIONS.md"),
    ("lessons", "LESSONS.md"),
    ("index", "INDEX.md"),
    ("state", "PROJECT_STATE.md"),
)

# The run-start row naming the notes other agents keep (``agent_notes``). Kept
# in the same snapshot under this name, before the four files; absent when
# there are none. Not a file, so it has no drift line.
_AGENT_NOTES = "agent notes"


# Daemon event rows whose whole point is WHERE they sit in the conversation:
# a sub-agent finished, or a sub-agent is blocked waiting on an answer. A chat
# API's system-message *position* is not portable — our own Anthropic adapter
# hoists every system row into the top-level `system` param, and DeepSeek's
# serving stack does the equivalent server-side — so these rows ride the wire
# as positional `user` turns instead (backlog #37), content as written. Every
# other system row after the leading prompt rides the same way, framed with
# the runtime marker (spec 171 B1, ``_remap_system_rows``).
_POSITIONAL_EVENT_TAGS: frozenset[str] = frozenset({
    "sub_agent_terminal",
    "interaction_required",
    # Spec 112 A6: the daemon's end-of-run "what is worth recording" row.
    # Positional for the same reason — it is an instruction about the turn
    # that just ended, not a preamble fact.
    "memory_record",
})


class _Layer1Snap(NamedTuple):
    """One Layer-1 file as rendered for THIS run (spec 112 A1).

    ``row_text`` is the exact ``content`` of the injected system row (header
    included) or None when the file injected nothing; ``content_hash`` is the
    hash of the on-disk text the rendering came from, compared against the
    disk on every later call to produce the drift line (A3).
    """
    filename: str
    row_text: str | None
    content_hash: str


# Spec 112 A2: static per-file header on every injected Layer-1 row. The
# text never changes, so it costs one prefix miss at deploy and then nothing.
# 1109 R12: the "do not edit during the run" rule is stated once, in the
# memory section, instead of four times here.
_SNAPSHOT_HEADER = "[{filename} — snapshot taken when this run started]"

# Spec 112 A3: the drift note appended to the per-call runtime block (the
# tail, never the prefix) when a file's bytes on disk no longer match the
# snapshot the run started from. Absent when nothing changed.
_DRIFT_LINE = (
    "[MEMORY SNAPSHOT] {files} changed on disk during this run; the rows "
    "injected above are the snapshot taken when the run started. The files "
    "on disk already reflect your edits — do not apply them again. Read a "
    "file if you need its current content."
)


# 1109 R6: the same note for the semi-stable system block and the extra
# instructions/*.md row, which are frozen per run like Layer 1. Tail only.
_PROMPT_DRIFT_LINE = (
    "[PROMPT SNAPSHOT] {parts} changed on disk during this run; the system "
    "prompt above keeps the start-of-run version until the next run. A change "
    "you made is already in effect, so do not re-read it; read the file only "
    "if someone else changed it and the task depends on it."
)


# The sections of the system prompt that hold the user's rules. In a project
# with topic pages a change in one is sent with the next message.
_RULE_PARTS = ("global preferences", "About the User", "project_goals.md", "user_directives.md")


@dataclass
class _SemiSnap:
    """The semi-stable block and the ``[Project Instructions]`` text as
    injected for the current run (1109 R6). ``parts`` is the builder's
    ``(label, text)`` split, used only to name what drifted (None when the
    builder does not offer it)."""
    text: str
    parts: list[tuple[str, str]] | None
    instructions: str | None


def _content_hash(content: str | None) -> str:
    return hashlib.sha1((content or "").encode("utf-8")).hexdigest()

# Fraction of the model's raw context window at which the next turn boundary
# compacts. See compaction_threshold_tokens() for why this is taken off the raw
# window rather than the usable budget.
_COMPACT_FRACTION = 0.80

# Share of the raw window the tail a compaction keeps may fill (spec 086).
# With the 80% trigger this leaves room for the fixed rows and the summary and
# puts the next compaction well away from the last one.
_KEEP_FRACTION = 0.30

# Bounds on the estimate/real token ratio that calibrates the sliding window.
# Measured before 1130: Chinese ~2.1 (then escaped \uXXXX; since 1130 counted
# one token per character, ~1.4), plain English ~0.9, hex dumps ~0.3.
_RATIO_MIN = 0.25
_RATIO_MAX = 4.0

# Tokens held back for the model's reply. The daemon never overrides this, so
# it is also what a read-only caller (the context endpoint) must assume.
DEFAULT_RESPONSE_RESERVE = 20_000


def compaction_threshold_tokens(
    window: int, reserve: int = DEFAULT_RESPONSE_RESERVE,
) -> int:
    """Prompt size at which the next turn boundary compacts.

    ``_COMPACT_FRACTION`` of the RAW window, not of the usable budget. The
    composer's context line draws a bar spanning the whole window and marks
    this point on it; deriving the trigger from the budget put that mark
    anywhere between 31% (32k models) and 78% (1M) of the bar, because the
    fixed reply reserve is a third of a small window and a rounding error in a
    large one. Off the raw window it sits at a flat 80% for every model in
    ``providers.json`` bar two.

    The fallback protects those two. 80% of a 32k window leaves 6.5k — a third
    of the reserve — so anything under ``5 * reserve`` (the size at which 20%
    of the window IS the reserve) keeps the original budget-derived rule, and
    those models' behaviour is unchanged.

    Module-level and pure on purpose: the API's context endpoint computes the
    mark the UI draws from THIS function, so the mark cannot drift away from
    the trigger it claims to predict.
    """
    if window - _COMPACT_FRACTION * window >= reserve:
        return int(_COMPACT_FRACTION * window)
    budget_rule = int(_COMPACT_FRACTION * (window - reserve))
    # A window at or under the reserve makes the budget rule zero or negative,
    # which would read as "always compact" and loop the agent through
    # compaction forever. No registry entry is that small (32k is the floor),
    # but the trigger must not be a landmine if one ever is.
    return budget_rule if budget_rule > 0 else int(_COMPACT_FRACTION * window)

# Spec 112 A6: the ``_kind`` tag on every row the end-of-run memory record
# turn produces (the [MEMORY] ask, the model's edits, its closing text; a
# pinned worker's reminder and its lifecycle rows). Defined here, where the
# window is cut, and re-exported by agent_os.agent.loop.
MEMORY_RECORD_KIND = "memory_record"
# Spec 146: the row recording that an ask opened in this conversation. It only
# feeds the chat line and the composer tray; the model never sees it.
ASK_CARD_KIND = "ask_card"


def ask_card_row(ask) -> dict:
    return {
        "role": "system",
        "content": ask.text,
        "source": "daemon",
        "_kind": ASK_CARD_KIND,
        "_meta": {"event": "ask_opened", "ask_id": ask.id, "due": ask.due},
    }


# Spec 124 §3.7 follow-up (2026-10-21): the one row a tidy pass leaves in the
# session that triggered it ("Memory tidied: …"). Bookkeeping like the record
# turn's rows: never in the window, the recap, the reply badge or the live
# activity feed; the chat renders it as a collapsed capsule.
MEMORY_TIDY_KIND = "memory_tidy"

# The ``_meta.event`` of the daemon's task row that starts a Memory session
# run (agent_manager.run_memory_turn); the Memory session's window starts there.
MEMORY_TASK_EVENT = "memory_task"

# Spec 161: the daemon's turn that hands a dispatched worker's result back to
# the worker that dispatched it (a pinned or automation-assigned worker). Only
# that one user row carries it: the instruction is addressed to the worker, so
# it is never the user's message, never in the recap, and never in the Orbital
# loop's window after a pin switch. The follow-up reply is an ordinary row.
WORKER_RESULT_KIND = "worker_result"

# Spec 241: the card of an agent a worker started itself (Claude Code's Agent
# tool). For the chat only: that worker reads its agent's result natively.
OWN_AGENT_KIND = "own_agent"

# Kinds the sliding window never carries (spec 112: finished record turns
# leave together; spec 161: the worker-result instruction).
WINDOW_EXCLUDED_KINDS = frozenset(
    {MEMORY_RECORD_KIND, MEMORY_TIDY_KIND, ASK_CARD_KIND, WORKER_RESULT_KIND,
     OWN_AGENT_KIND})

# Frame for the per-call runtime block so the model reads it as an injected
# runtime note rather than something the user typed (backlog #38).
_RUNTIME_MARKER = "[runtime]"
_RUNTIME_SEP = "\n\n"


# Spec 160 round 4: a daemon instruction for ONE turn, folded into the user
# message it answers (never a system row: DeepSeek hoists those). The model
# reads it only while that message is the latest user turn; the chat never
# shows it.
_TURN_NOTE_RE = re.compile(r"\s*<orbital_turn_note>.*?</orbital_turn_note>", re.DOTALL)


def strip_turn_notes(messages: list[dict]) -> list[dict]:
    """Every user message's ``<orbital_turn_note>`` except the latest user
    message's, removed from the copy bound for the provider (the session row
    is never touched). The latest user message is the turn being answered."""
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"),
                    default=-1)
    out = []
    for i, msg in enumerate(messages):
        content = msg.get("content")
        if (i != last_user and msg.get("role") == "user" and isinstance(content, str)
                and "<orbital_turn_note>" in content):
            msg = {**msg, "content": _TURN_NOTE_RE.sub("", content)}
        out.append(msg)
    return out


class ContextManager:
    """Assembles context for each LLM call: system prompt + layers + sliding window."""

    def __init__(
        self,
        session,
        prompt_builder,
        base_prompt_context: PromptContext,
        model_context_limit: int = 128_000,
        response_reserve: int = DEFAULT_RESPONSE_RESERVE,
        workspace_files=None,
        sub_agent_provider=None,
        scope_projects_provider=None,
        sub_agent_deployment_instructions_provider=None,
        safe_mode_provider=None,
    ):
        self._session = session
        self._prompt_builder = prompt_builder
        self._base_ctx = base_prompt_context
        self._model_context_limit = model_context_limit
        self._response_reserve = response_reserve
        # Always have a WorkspaceFileManager: if the caller didn't supply one,
        # build one from the prompt context's workspace. Both paths resolve the
        # same flat orbital/ layout via ProjectPaths post-TASK-02, so there is
        # no longer a meaningful "fallback" branch.
        if workspace_files is None and base_prompt_context.workspace:
            workspace_files = WorkspaceFileManager(base_prompt_context.workspace)
        self._workspace_files = workspace_files
        # State checkpoint metadata — updated by AgentLoop after each refresh
        self._last_checkpoint_turn: int | None = None
        self._last_checkpoint_ts: str | None = None
        self._turns_since_last_update: int | None = None
        # Async consolidation visibility — AgentLoop sets these at spawn /
        # completion of each background pass so the hygiene flag and the
        # "State checkpoint:" status line can render scheduler state.
        self._last_checkpoint_outcome: str | None = None
        self._refresh_in_flight: bool = False
        self._refresh_in_flight_since_turn: int | None = None
        # Memory-editor trigger (spec 089 §4.2): callable(list[file_key]),
        # installed by AgentLoop; prepare() calls it whenever a live Layer-1
        # file is over its soft budget. Never raises into prepare().
        self._on_memory_over_budget = None
        self._sub_agent_provider = sub_agent_provider  # callable() -> list[dict]
        self._scope_projects_provider = scope_projects_provider  # callable() -> list[dict]
        self._sub_agent_deployment_instructions_provider = (
            sub_agent_deployment_instructions_provider
        )  # callable() -> str
        # callable() -> bool: the project's safe-mode switch, read on every
        # prepare() so the prompt follows a flip from the next call (the
        # permission tools' availability reads the same switch). None keeps
        # ``base_prompt_context.safe_mode``.
        self._safe_mode_provider = safe_mode_provider
        # Spec 112: the record turn's rows are its own mini-conversation and
        # are in the window only while it runs (AgentLoop sets this for the
        # duration of ``_memory_record_turn``). Every later call drops them:
        # the [MEMORY] row carries a full copy of PROJECT_STATE, and keeping
        # five of those in history costs 2-10k tokens a run and shows the
        # model stale state alongside the snapshot.
        self.include_memory_record_rows: bool = False
        # Whether this agent's runs end in a record turn (AgentLoop sets it).
        self.asked_to_record: bool = False
        # Spec 112 A1/A5: the Layer-1 rows as rendered for the current run
        # (None until the run's first prepare()), and the number of assistant
        # messages in the model view when the run began (None = no run has
        # begun on this manager, which keeps the legacy per-call media
        # pruning for callers that never call begin_run()).
        self._layer1_snapshot: dict[str, _Layer1Snap] | None = None
        # 1109 R6: the semi-stable block + [Project Instructions] text for
        # the current run (None until the run's first prepare()).
        self._semi_snapshot: _SemiSnap | None = None
        # The safe-mode value the semi-stable snapshot was taken under: its
        # network section follows the switch, so a flip retakes it.
        self._semi_safe_mode: bool | None = None
        self._semi_drift_memo: tuple[str, list[str]] | None = None
        # A project with topic pages (``topics``): what the first run of this
        # conversation was shown, kept across runs so the start of the
        # conversation never changes, and the later changes, each tied to the
        # message it is sent after. A compaction starts over.
        self._topic_parts: dict | None = None
        self._topic_row: str = ""
        self._topic_notes: list[tuple[dict, str]] = []
        self._topic_check: bool = False
        self._topic_scan: bool = False
        self._compacted: bool = False
        self._run_start_turn: int | None = None
        # Spec 124 §3.7: Layer-1 rows handed over by another run (the Memory
        # session starts from the triggering run's ``layer1_snapshot()``).
        # Consumed by the next ``begin_run()`` — one run only; later runs
        # read the disk again.
        self._adopted_layer1: list[tuple[str, str]] | None = None
        self._last_usage_pct: float = 0.0
        self._last_used_tokens: float = 0.0
        self._window_factor: float = 1.0
        self._recovery_injected: bool = False
        # Estimate-to-real calibration from the last call the provider
        # reported (record_prompt_tokens); neutral until then.
        self._estimate_ratio: float = 1.0
        self._overhead_estimate: float = 0.0
        self._last_estimated_tokens: float = 0.0
        self._rows_at_prepare: int | None = None
        self._compaction_hold: bool = False

    @property
    def usage_percentage(self) -> float:
        return self._last_usage_pct

    @property
    def model_context_limit(self) -> int:
        return self._model_context_limit

    def rebind_model(self, model: str, *, model_context_limit: int | None = None) -> None:
        """The session's model changed (a card switch on a live session).

        What this manager took from the model at construction must follow, or
        the next prompt names the old model in its ``Runtime:`` line and
        compaction, the usage percentage and the memory budgets stay sized
        for the old context window. A missing or non-positive window keeps
        the current one. Everything else in the prompt context is untouched.
        """
        if model and model != self._base_ctx.model:
            self._base_ctx = replace(self._base_ctx, model=model)
        if model_context_limit and model_context_limit > 0:
            self._model_context_limit = model_context_limit

    @property
    def compaction_threshold_tokens(self) -> int:
        """This session's compaction trigger — see the module-level function."""
        return compaction_threshold_tokens(
            self._model_context_limit, self._response_reserve,
        )

    def should_compact(self) -> bool:
        """True when the NEXT prompt would cross the compaction threshold.

        That is the last call's measured prompt plus what has been appended
        since (the tool results just added), in real tokens. Checking the
        projection instead of the last prompt compacts before the sliding
        window would have to cut the oldest rows, the user's task first.

        Right after a compaction one over-threshold check is skipped: the kept
        tail alone is too big, and compacting again at once would summarize
        nothing new. The sliding window trims that call; the next check
        compacts rows that have become old by then.
        """
        projected = self._projected_tokens()
        over = projected >= self.compaction_threshold_tokens
        if self._compaction_hold:
            self._compaction_hold = False
            if over:
                logger.warning(
                    "Prompt still over the compaction threshold right after "
                    "compacting (%d >= %d tokens); not compacting again this "
                    "call, the sliding window trims it",
                    projected, self.compaction_threshold_tokens,
                )
                return False
        return over

    def flush_fits(self) -> bool:
        """Whether one more prompt fits the usable window untrimmed.

        Gates the record turn that precedes a compaction (spec 112 A6). When
        the step that crossed the threshold also overflows the window, that
        turn would be built from a prompt the sliding window has cut, oldest
        rows (the user's task) first, and the agent would record from a
        partial view — so the loop skips it and compacts at once. (Named for
        the pre-compaction flush it originally gated; that turn is gone.)
        """
        return self._projected_tokens() <= self._model_context_limit - self._response_reserve

    def note_compacted(self) -> None:
        """The loop just compacted; see should_compact()."""
        self._compaction_hold = True
        self._compacted = True

    def compaction_keep_tokens(self) -> int:
        """Budget for the tail a compaction keeps, in estimate units."""
        return int(_KEEP_FRACTION * self._model_context_limit * self._estimate_ratio)

    def _projected_tokens(self) -> float:
        """The last prompt's measured size plus the rows appended since the
        prepare() that built it, in real tokens."""
        if self._rows_at_prepare is None:
            return self._last_used_tokens
        rows = self._session.get_messages()[self._rows_at_prepare:]
        added = sum(estimate_message_tokens(m) for m in rows)
        return self._last_used_tokens + added / self._estimate_ratio

    def record_prompt_tokens(self, tokens: int, overhead_estimate: float = 0.0) -> None:
        """Measure the last prompt by what the provider billed for it.

        prepare() leaves an estimate that escapes CJK to ``\\uXXXX`` and counts
        Chinese about 2x its real size, which would compact a Chinese-heavy
        session at ~40% of the real window (spec 086 §8.1). The loop calls
        this after every call that reported usage; a call that reported none
        keeps the estimate its own prepare() left.

        The usage ratio the next prompt shows the agent ("Context usage ~X%",
        and the "compacted soon" nudges above 85%) moves to the same measure,
        so the agent is not told to save state for a compaction that is still
        far away.

        The ratio of the estimate to this count calibrates the sliding window
        (prepare), so it runs out of room at the real budget instead of at ~46%
        of it on Chinese text, and compaction stays the only thing that relieves
        pressure. ``overhead_estimate`` is the estimate of what the request
        carried besides the messages (the tool schemas): the provider counts
        it, so the ratio must too, or a short prompt would read as ~0.3.
        """
        self._last_used_tokens = float(tokens)
        estimated = self._last_estimated_tokens + overhead_estimate
        if estimated > 0 and tokens > 0:
            self._estimate_ratio = min(_RATIO_MAX, max(_RATIO_MIN, estimated / tokens))
            self._overhead_estimate = overhead_estimate
        available_budget = self._model_context_limit - self._response_reserve
        if available_budget > 0:
            self._last_usage_pct = tokens / available_budget
        else:
            self._last_usage_pct = 1.0

    def reduce_window(self, factor: float = 0.5) -> None:
        self._window_factor *= factor

    def _inject_recovery_context(self) -> None:
        """Inject context from the most recent prior session log if Layer 1 files are incomplete."""
        self._recovery_injected = True

        # A quick task (no project) never inherits another quick task's chat.
        if self._base_ctx.is_scratch:
            return

        # Only inject into fresh sessions (no messages yet)
        if len(self._session.get_messages()) > 0:
            return

        workspace = self._base_ctx.workspace
        pp = ProjectPaths(workspace)
        goals_path = pp.project_goals
        state_path = pp.project_state

        # If both exist, normal cold resume - no injection needed
        if os.path.isfile(goals_path) and os.path.isfile(state_path):
            return

        # Find prior session files
        sessions_dir = pp.sessions_dir
        if not os.path.isdir(sessions_dir):
            return

        # Filename-stem comparison uses Format-2 (session_uuid); session_id
        # is the user-facing F1 and is not what's on disk.
        current_session_uuid = getattr(self._session, "session_uuid", None)
        session_files = []
        for fname in os.listdir(sessions_dir):
            if not fname.endswith(".jsonl"):
                continue
            # Exclude current session's file
            stem = fname[:-6]  # strip .jsonl
            if current_session_uuid and stem == current_session_uuid:
                continue
            fpath = os.path.join(sessions_dir, fname)
            session_files.append((os.path.getmtime(fpath), fpath))

        if not session_files:
            return

        # Sort by mtime descending, pick most recent
        session_files.sort(key=lambda x: x[0], reverse=True)
        most_recent_path = session_files[0][1]

        # Read all messages from the most recent prior session
        messages = []
        for line in read_text_lenient_raising(most_recent_path).split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                messages.append(json.loads(line))
            except json.JSONDecodeError:
                pass

        if not messages:
            return

        # Take last 20 messages
        tail = messages[-20:]

        # Format messages
        formatted_lines = []
        for msg in tail:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                formatted_lines.append(f"User: {content}")
            elif role == "assistant":
                tool_calls = msg.get("tool_calls")
                if tool_calls:
                    names = ", ".join(
                        tc.get("function", {}).get("name", "unknown")
                        for tc in tool_calls
                    )
                    formatted_lines.append(f"Assistant used: {names}")
                elif content:
                    formatted_lines.append(f"Assistant: {content}")
            # Skip "tool" and "system" roles

        if not formatted_lines:
            return

        injection_text = (
            "[RECOVERY CONTEXT] Your previous session ended unexpectedly before you "
            "could save your notes. Here are the last messages from that session for "
            "continuity:\n\n"
            + "\n".join(formatted_lines)
            + "\n\nUse this context to continue where you left off. If project_goals.md "
            "doesn't exist yet, create it based on what was discussed."
        )

        self._session.append_system(injection_text)

    def begin_run(self) -> None:
        """Mark a run boundary (spec 112): ``AgentLoop.run()`` entry and the
        point right after a compaction.

        Drops the Layer-1 snapshot so the next ``prepare()`` re-reads the four
        files and renders them afresh (A1), and advances the media-pruning
        horizon to the current number of assistant messages so everything the
        previous run produced is now eligible for pruning while nothing this
        run produces is (A5). Nothing on disk is touched or locked: the agent,
        the Memory session and external writers keep writing files as before;
        only the bytes injected into the prompt are frozen between boundaries.
        """
        keep = self._topic_parts is not None and not self._compacted
        self._compacted = False
        if keep:
            self._topic_check = True
        else:
            self._topic_parts, self._topic_notes = None, []
            self._semi_snapshot = None
        self._layer1_snapshot = None
        self._semi_drift_memo = None
        if self._adopted_layer1 is not None:
            self._layer1_snapshot = self._install_adopted(self._adopted_layer1)
            self._adopted_layer1 = None
        self._run_start_turn = sum(
            1 for m in self._session.get_model_messages()
            if m.get("role") == "assistant"
        )

    def adopt_layer1_snapshot(self, rows: list[tuple[str, str]]) -> None:
        """Start the NEXT run from these ``(filename, row_text)`` rows instead
        of rendering the files (spec 124 §3.7): the Memory session injects
        the triggering run's rows byte-for-byte so its first call rides that
        run's prefix. The drift note still compares the disk against the
        bytes as they are now, so a file that changed since is named."""
        self._adopted_layer1 = list(rows)

    def _install_adopted(self, rows: list[tuple[str, str]]) -> dict[str, _Layer1Snap]:
        by_name = {filename: row_text for filename, row_text in rows}
        snapshot: dict[str, _Layer1Snap] = {
            _AGENT_NOTES: _Layer1Snap(_AGENT_NOTES, by_name.get(_AGENT_NOTES), "")}
        for key, filename in _LAYER1_FILES:
            content = self._workspace_files.read(key) if self._workspace_files is not None else None
            snapshot[key] = _Layer1Snap(filename, by_name.get(filename), _content_hash(content))
        return snapshot

    def layer1_snapshot(self) -> list[tuple[str, str]]:
        """The current run's injected Layer-1 rows as ``(filename, row_text)``.

        ``row_text`` is the exact ``content`` string of the ``role:"system"``
        row ``prepare()`` injects (static header included), in injection
        order; files that injected nothing are omitted. Empty before the run's
        first ``prepare()``. Spec 124 §3.7's Memory session starts its prompt
        from these same bytes so its first call hits the prefix cache. This
        is not spec 125's ``fork_prefix()`` — no tool schemas, no semi-stable
        block — just the rendering.
        """
        if not self._layer1_snapshot:
            return []
        return [
            (snap.filename, snap.row_text)
            for _key, snap in self._layer1_snapshot.items()
            if snap.row_text is not None
        ]

    def prepare(self) -> list[dict]:
        """Build context: system prompt + layer injections + sliding window."""
        if not self._recovery_injected:
            self._inject_recovery_context()

        available_budget = self._model_context_limit - self._response_reserve

        # Update transient fields in PromptContext
        active_subs = self._sub_agent_provider() if self._sub_agent_provider else []
        safe_mode = self._base_ctx.safe_mode
        if self._safe_mode_provider is not None:
            try:
                safe_mode = bool(self._safe_mode_provider())
            except Exception:  # noqa: BLE001 — an unreadable switch keeps the last value
                logger.debug("safe_mode_provider failed", exc_info=True)
        # Compute turns_since_last_update for the checkpoint metadata block.
        # We don't have a turn counter here; the loop passes iteration via
        # _last_checkpoint_turn. The delta is stored separately on the loop
        # and threaded in as a plain integer each turn.
        ctx = replace(
            self._base_ctx,
            # Minute granularity: microseconds served nothing and rewrote the
            # runtime block on every single call (backlog #38 churn trim).
            datetime_now=datetime.now().isoformat(timespec="minutes"),
            context_usage_pct=self._last_usage_pct,
            active_sub_agents=active_subs,
            scope_projects=(
                self._scope_projects_provider()
                if self._scope_projects_provider else self._base_ctx.scope_projects
            ),
            sub_agent_deployment_instructions=(
                self._sub_agent_deployment_instructions_provider()
                if self._sub_agent_deployment_instructions_provider
                else self._base_ctx.sub_agent_deployment_instructions
            ),
            last_state_update_turn=self._last_checkpoint_turn,
            last_state_update_ts=self._last_checkpoint_ts,
            turns_since_last_update=(
                None if self._last_checkpoint_turn is None
                else getattr(self, "_turns_since_last_update", None)
            ),
            last_state_update_outcome=self._last_checkpoint_outcome,
            refresh_in_flight=self._refresh_in_flight,
            refresh_in_flight_since_turn=self._refresh_in_flight_since_turn,
            safe_mode=safe_mode,
        )

        # Build system prompt
        cached_prefix, semi_fresh, truly_dynamic = self._prompt_builder.build(ctx)
        system_prompt = cached_prefix

        # Read Layer 1 files from disk
        workspace = self._base_ctx.workspace
        pp = ProjectPaths(workspace)

        # 1109 R6: the semi-stable block sits ahead of the whole history and
        # is built from files the agent and the user change mid-run (user
        # memory, user_directives.md, project_goals.md, skills, deployment
        # instructions; instructions/*.md for the Layer-3 row). Like Layer 1
        # (spec 112 A1) it is taken once per run and reused byte-for-byte;
        # a change takes effect at the next begin_run(), and the tail names
        # it meanwhile.
        #
        # 2026-11-29: a session with no project (Quick Tasks, stored in the
        # hidden scratch project) carries no project memory: every quick task
        # shares the scratch workspace, so its Layer-1 files and
        # instructions/ are an earlier, unrelated task's notes. They stay on
        # disk untouched; they are just not read here.
        project_memory = not self._base_ctx.is_scratch
        instructions_fresh = (self._read_instructions(pp.instructions_dir)
                              if project_memory else None)
        if self._semi_snapshot is not None and self._semi_safe_mode != ctx.safe_mode:
            # Safe mode flipped mid-run: the network section and the offered
            # tools change on this call, so the snapshot is taken again.
            self._semi_snapshot = None
        if self._semi_snapshot is None:
            self._semi_snapshot = _SemiSnap(
                semi_fresh, self._semi_parts(ctx), instructions_fresh)
            self._semi_safe_mode = ctx.safe_mode
        topic_pages = (project_memory and self._workspace_files is not None
                       and topics.active(workspace))
        topic_row = self._topic_memory(ctx, semi_fresh, instructions_fresh) if topic_pages else ""
        semi_snap = self._semi_snapshot
        semi_stable = semi_snap.text
        prompt_drift: list[str] = []
        if semi_fresh != semi_snap.text:
            prompt_drift.extend(self._semi_drift_labels(ctx, semi_fresh))
        if instructions_fresh != semi_snap.instructions:
            prompt_drift.append("instructions/")

        system_tokens = self._estimate_tokens(system_prompt)
        semi_stable_tokens = self._estimate_tokens(semi_stable)
        dynamic_tokens = self._estimate_tokens(truly_dynamic)

        layer_messages: list[dict] = []

        # Layer 1: PROJECT_STATE / DECISIONS / LESSONS / INDEX, injected
        # newest-within-budget (memory_entries.inject_view): durable files inject
        # the newest entries that fit PLUS the oldest few foundational ones;
        # volatile files head-trim. Budgets derive from the active model's
        # context window (already resolved into model_context_limit from
        # providers.json) — never hardcoded. Overflow is safe ONLY because the
        # session-end hard cap demotes durable overflow to an archive that INDEX
        # points to (do not drop a durable entry from injection un-pointed).
        from agent_os.agent import memory_entries as _mem
        _budgets = _mem.budgets_for_window(self._model_context_limit)
        # Scheduler-state snapshot so the hygiene flag renders as a state
        # machine (in-flight / failed-merge / merged-but-large) instead of a
        # repeating alarm the agent reads as "the tool failed".
        _refresh_view = _mem.RefreshView(
            in_flight=self._refresh_in_flight,
            in_flight_since_turn=self._refresh_in_flight_since_turn,
            last_outcome=self._last_checkpoint_outcome,
            last_turn=self._last_checkpoint_turn,
        )
        soft_flags: list[str] = []
        over_budget: list[str] = []
        drifted: list[str] = []
        if topic_pages:
            if topic_row:
                layer_messages.append({"role": "system", "content": topic_row})
            state_flag = _mem.soft_flag(self._workspace_files.read("state"), "state",
                                        refresh=_refresh_view)
            if state_flag:
                soft_flags.append(state_flag)
        elif self._workspace_files is not None and project_memory:
            # Spec 112 A1: the rendering is taken once per run and reused
            # byte-for-byte on every later call (the provider's prefix cache
            # depends on it); the disk is still read every call, but only for
            # the hygiene flags and the drift line, both of which ride the
            # tail. The view text is opaque here — whatever inject_view
            # renders is what gets frozen.
            taking = self._layer1_snapshot is None
            if taking:
                from agent_os.agent import agent_notes
                self._layer1_snapshot = {_AGENT_NOTES: _Layer1Snap(
                    _AGENT_NOTES, agent_notes.section(self._base_ctx.workspace) or None, "")}
            notes = self._layer1_snapshot.get(_AGENT_NOTES)
            if notes is not None and notes.row_text is not None:
                layer_messages.append({"role": "system", "content": notes.row_text})
            for key, filename in _LAYER1_FILES:
                content = self._workspace_files.read(key)
                if content:
                    if key in _mem.MODEL_TIDY_KEYS and _mem.over_soft_budget(content, key):
                        over_budget.append(key)
                    flag = _mem.soft_flag(content, key, refresh=_refresh_view)
                    if flag:
                        soft_flags.append(flag)
                digest = _content_hash(content)
                if taking:
                    view = (_mem.inject_view(content, key, _budgets[key]["hard"])
                            if content else None)
                    row_text = (
                        _SNAPSHOT_HEADER.format(filename=filename) + "\n" + view
                        if view else None
                    )
                    self._layer1_snapshot[key] = _Layer1Snap(filename, row_text, digest)
                snap = self._layer1_snapshot[key]
                if snap.content_hash != digest:
                    drifted.append(filename)
                if snap.row_text is not None:
                    layer_messages.append({
                        "role": "system",
                        "content": snap.row_text,
                    })

        # Asks (spec 089 §3, spec 139 A) are NOT injected: the prompt's fixed
        # "## Asks" section tells the agent to read ASKS.md itself before
        # opening or closing one. Pasting the open + dropped lists into the
        # per-call tail cost ~1.5–2k never-cached tokens on every call (the
        # tail moves off the prefix on the next call).

        # Layer 3: instructions/*.md, as frozen for the run (1109 R6).
        instructions_content = semi_snap.instructions
        if instructions_content:
            layer_messages.append({
                "role": "system",
                "content": f"[Project Instructions]\n{instructions_content}",
            })

        # (The first-call-only "cold resume" row — a second, unbudgeted copy
        # of the same four Layer-1 files that vanished on the second call and
        # broke the prefix cache every session — was removed 2026-10-20; the
        # Layer-1 rows above are the resume context.)

        # Estimate layer tokens
        layer_tokens = sum(
            estimate_message_tokens(m) for m in layer_messages
        )

        # Calculate remaining budget for sliding window. The estimate runs ~2x
        # over on Chinese and ~0.3x under on token-dense text, so the budget is
        # converted to estimate units with the ratio the last reported call
        # measured (1.0 before any), leaving room for the tool schemas.
        calibrated_budget = available_budget * self._estimate_ratio - self._overhead_estimate
        remaining = calibrated_budget - system_tokens - semi_stable_tokens - dynamic_tokens - layer_tokens
        remaining = max(0, int(remaining * self._window_factor))

        # Get sliding window from session. Spec 112: finished record turns
        # never ride along (their every row is tagged, so the assistant
        # tool-call rows and their results leave together and
        # _validate_tool_results sees a consistent window). Only the turn in
        # progress is in, so the model is asked once (spec 142).
        # 1130 item 3a: a Memory session run is a fresh context: the shared
        # prefix above (byte-identical to the triggering run's) plus only the
        # rows from this run's task row on. Earlier runs stay in the
        # transcript on disk; replaying them cost ~440K input tokens a call.
        sliding_window = self._session.get_recent(
            remaining,
            exclude_kind=set(WINDOW_EXCLUDED_KINDS),
            keep_tail_kind=MEMORY_RECORD_KIND if self.include_memory_record_rows else None,
            since_event=(MEMORY_TASK_EVENT
                         if getattr(self._session, "origin", None) == "memory" else None),
        )

        if self._topic_notes and topic_pages:
            sliding_window = self._with_topic_notes(sliding_window)

        # Remap non-standard roles for LLM compatibility
        sliding_window = self._sanitize_roles(sliding_window)

        # Daemon event rows ride the wire as positional turns
        sliding_window = self._remap_positional_events(sliding_window)
        # Spec 160 round 4: a one-turn daemon note rides one user message;
        # every older message is sent without it.
        sliding_window = strip_turn_notes(sliding_window)

        # Apply tool result pruning on old messages
        sliding_window = self._prune_old_tool_results(sliding_window)

        # Spec 171 B1: every other system row rides where it sits, framed.
        # After strip_turn_notes, so a notice never takes a typed message's
        # one-turn note.
        sliding_window = self._remap_system_rows(sliding_window)

        # Assemble final context
        result: list[dict] = []

        # System prompt (static, always cached)
        result.append({"role": "system", "content": system_prompt})

        # Semi-stable content (cached when session state unchanged)
        if semi_stable:
            result.append({"role": "system", "content": semi_stable})

        # Layer 3 instructions come before Layer 1 state
        for msg in layer_messages:
            if "[Project Instructions]" in msg.get("content", ""):
                result.append(msg)

        # Layer 1 state files
        for msg in layer_messages:
            if "[Project Instructions]" not in msg.get("content", ""):
                result.append(msg)

        # Sliding window
        result.extend(sliding_window)

        # Validate tool results: ensure every tool_call has a matching result
        result = self._validate_tool_results(result)

        # The Layer-1 files were measured above, so this is where an
        # over-budget file schedules the memory editor — whoever wrote it (an
        # external agent included). The scheduler is single-flight, debounced
        # and gated on a change since the last pass; it only ever starts a
        # background task.
        if over_budget and self._on_memory_over_budget is not None:
            try:
                self._on_memory_over_budget(over_budget)
            except Exception:  # noqa: BLE001 — a scheduler bug must not break a turn
                logger.warning("memory editor scheduling failed", exc_info=True)

        # Soft-cap memory-hygiene nudges go in the dynamic (uncached) slot —
        # NEVER the cached prefix — so a flag that churns while a file is over
        # threshold does not bust the prefix cache every turn.
        if soft_flags:
            truly_dynamic = (
                (truly_dynamic + "\n\n" if truly_dynamic else "")
                + "[MEMORY HYGIENE] " + " ".join(soft_flags)
            )

        # Spec 112 A3: name the files whose on-disk bytes drifted from the
        # run-start snapshot. Tail only — the prefix stays byte-identical.
        if drifted:
            truly_dynamic = (
                (truly_dynamic + "\n\n" if truly_dynamic else "")
                + _DRIFT_LINE.format(files=", ".join(drifted))
            )

        if prompt_drift and not topic_pages:   # there it comes with the next message
            truly_dynamic = (
                (truly_dynamic + "\n\n" if truly_dynamic else "")
                + _PROMPT_DRIFT_LINE.format(parts=", ".join(prompt_drift))
            )

        # Truly dynamic runtime context (timestamps, context budget) rides the
        # tail as a POSITIONAL turn — see _attach_runtime_block.
        self._attach_runtime_block(result, truly_dynamic)

        # Update usage percentage. `_last_used_tokens` is the measured prompt
        # size and drives should_compact(); `_last_usage_pct` stays a ratio of
        # the usable budget because that is what the sliding window and the
        # prompt's own hygiene warnings are scaled against. Both are the
        # estimate (converted with the last measured ratio) until the provider
        # reports this call's real count (record_prompt_tokens).
        estimated = sum(estimate_message_tokens(m) for m in result)
        self._last_estimated_tokens = estimated
        self._rows_at_prepare = len(self._session.get_messages())
        total_tokens = (estimated + self._overhead_estimate) / self._estimate_ratio
        self._last_used_tokens = total_tokens
        if available_budget > 0:
            self._last_usage_pct = total_tokens / available_budget
        else:
            self._last_usage_pct = 1.0

        # Reset window factor after use
        self._window_factor = 1.0

        logger.debug(
            "[CONTEXT_AUDIT] messages=%d system_msgs=%d history_msgs=%d total_chars=%d",
            len(result),
            sum(1 for m in result if m.get("role") == "system"),
            sum(1 for m in result if m.get("role") in ("user", "assistant", "tool")),
            sum(len(str(m.get("content", ""))) for m in result),
        )

        return result

    def _topic_memory(self, ctx: PromptContext, semi_fresh: str,
                      instructions_fresh: str | None) -> str:
        """The start row of a project with topic pages. Taken on the first
        run and kept; on a later run's first call what changed since is added
        after the newest message instead (``_topic_notes``)."""
        from agent_os.agent import topic_record, topic_views
        workspace = self._base_ctx.workspace
        budgets = memory_entries.budgets_for_window(self._model_context_limit)

        def old_view(key, text):
            return memory_entries.inject_view(text, key, budgets[key]["hard"])

        def shown() -> dict:
            parts = topic_views.collect(workspace, with_rules=False, old_view=old_view)
            by_label = dict(self._semi_parts(ctx) or [])
            parts["rules"] = {k: by_label[k] for k in _RULE_PARTS if k in by_label}
            if instructions_fresh:
                parts["rules"]["instructions/"] = instructions_fresh
            return parts

        def retake() -> None:
            self._semi_snapshot = _SemiSnap(semi_fresh, self._semi_parts(ctx), instructions_fresh)

        scan = bool(ctx.cold_start)
        if self._topic_parts is None:
            self._topic_parts = shown()
            # The rules are in the system prompt already.
            self._topic_row = topic_views.start_text(
                workspace, {**self._topic_parts, "rules": {},
                            "recording": topic_record.recording(workspace, reply=True)
                            if self.asked_to_record else ""})
            self._topic_notes, self._topic_scan = [], scan
            retake()
        elif self._topic_check:
            now = shown()
            old = dict(self._semi_snapshot.parts or [])
            new = dict(self._semi_parts(ctx) or [])
            other = {k for k in {*old, *new} if old.get(k) != new.get(k)} - set(_RULE_PARTS)
            before = self._topic_parts
            if scan or self._topic_scan or other:
                # Something else in the system prompt changed (skills, the
                # agents available): it is rewritten anyway, rules included.
                retake()
                before = {**before, "rules": now["rules"]}
            text = topic_views.change_text(before, now)
            rows = self._session.get_model_messages()
            if text and rows:
                self._topic_notes.append((rows[-1], text))
            self._topic_parts, self._topic_scan = now, scan
        self._topic_check = False
        return self._topic_row

    def _with_topic_notes(self, window: list[dict]) -> list[dict]:
        """``window`` with each change note right after the message it was
        first sent with. One whose message is no longer in the window leads
        it: the change still holds."""
        places = {id(m): i for i, m in enumerate(window)}
        at: dict[int, list[dict]] = {}
        for anchor, text in self._topic_notes:
            at.setdefault(places.get(id(anchor), -1), []).append(
                {"role": "system", "content": text})
        out = list(at.get(-1, []))
        for i, m in enumerate(window):
            out.append(m)
            out.extend(at.get(i, []))
        return out

    def _semi_parts(self, ctx: PromptContext) -> list[tuple[str, str]] | None:
        parts_fn = getattr(self._prompt_builder, "semi_stable_parts", None)
        if not callable(parts_fn):
            return None
        try:
            return list(parts_fn(ctx))
        except Exception:  # noqa: BLE001 — naming the drift is best-effort
            logger.debug("semi_stable_parts failed", exc_info=True)
            return None

    def _semi_drift_labels(self, ctx: PromptContext, semi_fresh: str) -> list[str]:
        """Labels of the semi-stable sections that differ from the run's
        snapshot. Memoised on the fresh text, so a file that changed once
        costs one extra section build, not one per call."""
        memo = self._semi_drift_memo
        if memo is not None and memo[0] == semi_fresh:
            return list(memo[1])
        old = self._semi_snapshot.parts if self._semi_snapshot else None
        new = self._semi_parts(ctx)
        if old is None or new is None:
            labels = ["the system prompt's project sections"]
        else:
            old_by, new_by = dict(old), dict(new)
            order = [label for label, _ in new] + [l for l, _ in old if l not in new_by]
            labels = [label for label in order if old_by.get(label) != new_by.get(label)]
            if not labels:
                labels = ["the system prompt's project sections"]
        self._semi_drift_memo = (semi_fresh, labels)
        return list(labels)

    _VALID_LLM_ROLES = {"system", "user", "assistant", "tool"}

    @staticmethod
    def _sanitize_roles(messages: list[dict]) -> list[dict]:
        """Filter non-standard roles for LLM API compatibility.

        v5: Sub-agent output goes to transcripts, not the management session.
        role='agent' messages should no longer appear in the sliding window.
        If one is found, log a warning and drop it.
        """
        result = []
        for msg in messages:
            role = msg.get("role")
            if role in ContextManager._VALID_LLM_ROLES:
                result.append(msg)
            elif role == "agent":
                source = msg.get("source", "sub-agent")
                logger.warning(
                    "Unexpected role='agent' message from %s in management session "
                    "(v5 transcript isolation should prevent this). Dropping.",
                    source,
                )
            # else: drop messages with unknown roles
        return result

    @staticmethod
    def _remap_positional_events(messages: list[dict]) -> list[dict]:
        """Emit tagged daemon event rows as positional ``user`` turns.

        A wake event only means what it means WHERE it sits — "your worker just
        finished" at the end of the conversation. ``role:"system"`` cannot carry
        that: ``translate_messages_to_anthropic`` hoists every system row into
        the top-level ``system`` param (position discarded by design), and
        DeepSeek's serving stack concatenates them at the front too. The event
        lands in the preamble next to the static prompt, the model's view of the
        *conversation* still ends at "Dispatched… awaiting completion", and the
        manager goes back to waiting forever (backlog #37).

        Provider-independent on purpose: one wire shape, both adapters inherit
        it. These rows go out as written; every other system row is handled by
        ``_remap_system_rows`` (spec 171 B1).

        The session row is never touched; only the copy bound for the provider.
        """
        remapped: list[dict] = []
        for msg in messages:
            meta = msg.get("_meta")
            if (
                msg.get("role") == "system"
                and isinstance(meta, dict)
                and meta.get("event") in _POSITIONAL_EVENT_TAGS
            ):
                msg = {**msg, "role": "user"}
            remapped.append(msg)
        return remapped

    @staticmethod
    def _remap_system_rows(messages: list[dict]) -> list[dict]:
        """Send every system row left in the window as a framed ``user`` turn.

        A mid-conversation system row (``[cancelled by user]``, the
        unsandboxed-run output, approval-dismissed, the loop's notices) is
        hoisted into the preamble by our Anthropic adapter and by DeepSeek, so
        it loses its place and changes the preamble: the whole conversation
        misses the prompt cache once per row (spec 171 B1). As a ``user`` turn
        it stays where it happened and only the tail is new.

        The ``[runtime]`` frame says the daemon wrote it, not the user. A row
        written inside a tool batch stays where it is here; each adapter moves
        it after the batch's results (``_ensure_tool_result_contiguity``).
        Kept as system: the compaction summary, which always leads the window.
        Dropped: rows with no text (shutdown marker, budget event), which
        carry nothing for the model. The session row is never touched.
        """
        remapped: list[dict] = []
        for msg in messages:
            if msg.get("role") != "system" or msg.get("_compaction"):
                remapped.append(msg)
                continue
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                content = f"{_RUNTIME_MARKER}\n{content}"
            elif isinstance(content, list) and content:
                content = [{"type": "text", "text": _RUNTIME_MARKER}, *content]
            else:
                continue
            remapped.append({**msg, "role": "user", "content": content})
        return remapped

    @staticmethod
    def _attach_runtime_block(messages: list[dict], block: str) -> None:
        """Append the per-call runtime block as a positional turn, in place.

        It used to trail as ``role:"system"``, on the assumption that appending
        it last kept everything before it cacheable. True for Anthropic and
        MiniMax, exactly backwards for DeepSeek: hoisted to the front, the
        per-call timestamp landed immediately after the static prefix and
        invalidated the entire conversation on every call — a 23.5% hit rate
        frozen at the prefix size, with a full 60-85K-token re-prefill each time
        (backlog #38, probe-proven).

        Folds into the final ``user`` turn when there is one, otherwise rides
        its own ``user`` row (the common tool-result tail). Never a system row.
        """
        if not block:
            return
        framed = f"{_RUNTIME_MARKER}\n{block}"
        tail = messages[-1] if messages else None
        if tail is not None and tail.get("role") == "user":
            content = tail.get("content")
            if isinstance(content, list):
                merged = [*content, {"type": "text", "text": framed}]
            elif isinstance(content, str) and content:
                merged = content + _RUNTIME_SEP + framed
            else:
                merged = framed
            messages[-1] = {**tail, "content": merged}
            return
        messages.append({"role": "user", "content": framed})

    @staticmethod
    def _validate_tool_results(messages: list[dict]) -> list[dict]:
        """Ensure every assistant tool_call has a matching tool result,
        and strip orphaned tool results that appear in wrong positions.

        Pass 1: If a result is missing, inject a synthetic error result to
        prevent LLM rejection of the conversation.

        Pass 2: Remove any role:"tool" message whose tool_call_id does not
        match a tool_calls entry in the immediately preceding assistant
        message block. This handles CANCELLED results appended far from
        their originating assistant message (e.g. after daemon crash).
        """
        # --- Pass 1: inject missing results ---
        result = list(messages)
        i = 0
        while i < len(result):
            msg = result[i]
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                expected_ids = {tc.get("id", "") for tc in msg["tool_calls"] if tc.get("id")}
                # Look ahead for tool results
                found_ids: set[str] = set()
                j = i + 1
                while j < len(result):
                    r = result[j]
                    if r.get("role") == "tool" and r.get("tool_call_id") in expected_ids:
                        found_ids.add(r["tool_call_id"])
                    elif r.get("role") == "assistant":
                        break  # Next assistant message — stop looking
                    j += 1

                missing = expected_ids - found_ids
                for tc_id in missing:
                    # Insert synthetic result right after the last found result
                    insert_pos = i + 1 + len(found_ids)
                    result.insert(insert_pos, {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": "Error: Tool result was lost. The tool may not have executed.",
                    })
            i += 1

        # --- Pass 2: strip orphaned tool results ---
        valid_tool_ids: set[str] = set()
        cleaned: list[dict] = []
        for msg in result:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                valid_tool_ids = {
                    tc.get("id", "") for tc in msg["tool_calls"] if tc.get("id")
                }
                cleaned.append(msg)
            elif role == "tool":
                tc_id = msg.get("tool_call_id", "")
                if tc_id in valid_tool_ids:
                    valid_tool_ids.discard(tc_id)
                    cleaned.append(msg)
                # else: orphaned tool result — drop it
            else:
                # user, system, or assistant without tool_calls.
                # Do NOT reset valid_tool_ids — tool results can appear
                # after user messages (e.g. approval flow appends result
                # after a user message was injected).  valid_tool_ids is
                # only reset when the next assistant-with-tool_calls is
                # encountered (line 342), which is consistent with Pass 1's
                # look-ahead that also spans past user messages.
                cleaned.append(msg)

        return cleaned

    def _prune_old_tool_results(self, messages: list[dict]) -> list[dict]:
        """Replace stale media tool results with a one-liner. In-memory only.

        Browser screenshots are always replaced, browser snapshots after 2
        turns, image-bearing results after 1 turn. Nothing else is touched.

        Text results are never rewritten here. A rule that rewrites whatever
        just crossed a moving age horizon changes one mid-history message on
        every call, and the provider's prompt cache misses from that message
        on (spec 086). Text is bounded at ingest instead (``ReadTool`` caps at
        10% of the window, ``Session._cap_tool_result`` at 30%,
        ``_prefilter_shell`` keeps the last 200 lines) and leaves the prompt
        only through compaction or supersession (``tool_result_lifecycle``).

        "Turns" are counted as assistant messages (LLM responses), not raw
        message indices, so multi-message tool batches within one turn are
        not over-pruned.

        Spec 112 A5: the TTLs only apply to results from turns BEFORE the
        current run began (``begin_run()`` records the horizon). A snapshot
        taken in this run stays intact however many turns ago it was, so the
        prompt only ever changes at its tail within a run; the previous run's
        expired media is pruned once, on the next run's first call — one miss
        instead of one per call. Screenshots are replaced regardless (they
        are stable: the same one-liner on every call). A manager that never
        began a run (``_run_start_turn`` None) keeps the per-call TTLs.
        """
        if len(messages) <= 2:
            return messages

        run_start = getattr(self, "_run_start_turn", None)
        run_turns = 0
        if run_start is not None:
            session = getattr(self, "_session", None)
            if session is not None:
                total_now = sum(
                    1 for m in session.get_model_messages()
                    if m.get("role") == "assistant"
                )
                run_turns = max(0, total_now - run_start)

        # Pre-compute the LLM turn index for each message.
        # A "turn" increments each time an assistant message appears.
        total_turns = sum(1 for m in messages if m.get("role") == "assistant")
        turn_at: list[int] = []
        current_turn = 0
        for msg in messages:
            if msg.get("role") == "assistant":
                current_turn += 1
            turn_at.append(current_turn)

        pruned = []
        for i, msg in enumerate(messages):
            if msg.get("role") != "tool":
                pruned.append(msg)
                continue

            llm_turns_ago = total_turns - turn_at[i]
            meta = msg.get("_meta", {})

            # Browser screenshot: always replace (no useful text content)
            if meta.get("screenshot_path") and not meta.get("snapshot_stats"):
                new_msg = dict(msg)
                new_msg["content"] = f"[Screenshot saved to {meta['screenshot_path']}]"
                pruned.append(new_msg)
                continue

            # Age measured against the run-start horizon, not the moving
            # total: negative = produced in this run (never rewritten until
            # the run ends); otherwise the TTLs read exactly as they did at
            # the run's first call, so a decision never flips mid-run.
            age = llm_turns_ago - run_turns
            if age < 0:
                pruned.append(msg)
                continue

            # Browser snapshot: aggressive 2-turn TTL
            if meta.get("snapshot_stats") and age > 2:
                stats = meta["snapshot_stats"]
                url = meta.get("url", "unknown")
                ref_count = stats.get("refs", 0)
                new_msg = dict(msg)
                new_msg["content"] = f"[Snapshot of {url} — {ref_count} elements. Run snapshot for current.]"
                pruned.append(new_msg)
                continue

            # Image-bearing tool results: aggressive 1-turn TTL
            content = msg.get("content", "")
            if age > 1 and isinstance(content, list):
                has_image = any(
                    isinstance(b, dict) and b.get("type") in ("image_url", "image")
                    for b in content
                )
                if has_image:
                    text_parts = [
                        b.get("text", "") for b in content
                        if isinstance(b, dict) and b.get("type") == "text"
                    ]
                    summary = " ".join(text_parts)[:200] or "[image]"
                    image_path = meta.get("image_path", meta.get("screenshot_path", ""))
                    if image_path:
                        ref = f"[Image: {image_path}] {summary}"
                    else:
                        ref = f"[Image analyzed] {summary}"
                    new_msg = dict(msg)
                    new_msg["content"] = ref
                    pruned.append(new_msg)
                    continue

            pruned.append(msg)
        return pruned

    @staticmethod
    def _estimate_tokens(text: str) -> float:
        """Approximate token count (``token_utils.estimate_text_tokens``:
        ASCII ``len / 4``, any other character one token)."""
        return estimate_text_tokens(text)

    @staticmethod
    def _read_instructions(instructions_dir: str) -> str | None:
        """Read and concatenate all .md files in instructions dir, sorted alphabetically."""
        if not os.path.isdir(instructions_dir):
            return None
        files = sorted(
            f for f in os.listdir(instructions_dir)
            if f.endswith(".md") and f not in ("project_goals.md", "user_directives.md")
        )
        if not files:
            return None
        parts = []
        for filename in files:
            filepath = os.path.join(instructions_dir, filename)
            # User-dropped files — the likeliest to be GBK (spec 141). Read
            # leniently, never rewritten.
            text = read_text_lenient(filepath)
            if text is not None:
                parts.append(text)
        return "\n\n".join(parts) if parts else None
