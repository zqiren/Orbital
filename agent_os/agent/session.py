# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Conversation session with JSONL persistence.

Owned by Component A. The session is an append-only log of all messages,
persisted to a JSONL file. Provides sliding window over recent messages.
"""

from __future__ import annotations

import html
import io
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone

from agent_os.agent import blob_store
from agent_os.agents.retired import current_slug
from agent_os.agent.supervisor import read_state as read_supervisor_state, strip_supervisor
from agent_os.daemon_v2.session_index import is_user_row
from agent_os.agent.token_utils import estimate_message_tokens
from agent_os.utils.file_lock import session_lock
from agent_os.utils.text_io import read_text_lenient, read_text_lenient_raising

logger = logging.getLogger(__name__)


def _now() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


_NAME_MAX_LEN = 50

# Machine prefixes stamped into first user messages, which must never become
# the display name. Shapes mirror their producers — keep in sync:
#   - <attached_files> block: agent_os/api/routes/_attachment_formatter.py
#   - <use_skill> block (spec 132, after the attach block):
#     agent_os/api/routes/_skill_formatter.py
#   - queue wrapper: agent_os/queue/dispatcher.py (bracket header + the
#     HEADER_CONTRACT paragraph; the START/END markers below are that
#     contract's first and last sentences)
#   - the frontend classifier reads the same shapes: web/src/lib/sessionLabel.ts
#   - Orbital's block ahead of a worker's message: onboarding/text_clean.py
# The trigger prefix ("[Triggered by …") is deliberately NOT stripped — the
# frontend extracts the trigger's own name from it.
_ATTACHED_BLOCK_RE = re.compile(r"^<attached_files>\n([\s\S]*?)\n</attached_files>\n\n?")
_SKILL_BLOCK_RE = re.compile(r'^<use_skill name="([^"\n]*)"[^>\n]*>\n[\s\S]*?\n</use_skill>\n\n?')
_QUEUE_BRACKET_RE = re.compile(r"^\[QUEUE ITEM \|[^\]\n]*\]\n")
_QUEUE_CONTRACT_START = "You are working on a queue item."
_QUEUE_CONTRACT_END = "Do not end with plain text.\n"
# Chat-composer uploads are timestamp-prefixed (web/src/lib/attachment-upload.ts).
_UPLOAD_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{6}-")


# Spec 146: the wire form of a message answering an ask (web utils/askAnswer.ts).
# Several answers in one message repeat it, a blank line between them.
_ASK_ANSWER_RE = re.compile(r'^\[Answer to ask [0-9a-f]{6}, already closed: "[\s\S]*?"\]\n')
_NEXT_ANSWER_RE = re.compile(r'\n\n\[Answer to ask [0-9a-f]{6}, already closed: "[^\n]*"\]\n')


def _strip_machine_prefixes(text: str) -> tuple[str, str | None]:
    """Strip leading machine blocks from a first user message.

    Returns ``(remainder, attachment_fallback)`` where the fallback is the
    first attached file's basename (upload timestamp stripped), else the
    picked skill's name — used as the name when nothing human-typed remains.
    Order: Orbital's block for a worker, attach block, then the skill block,
    then the queue wrapper, then the ask-answer prefix.
    """
    from agent_os.onboarding.text_clean import strip_block
    text = strip_block(text)
    fallback = None
    m = _ATTACHED_BLOCK_RE.match(text)
    if m:
        for line in m.group(1).split("\n"):
            line = line.strip()
            if not line.startswith("- "):
                continue
            path = line[2:]
            paren = path.rfind(" (")
            if paren > 0:
                path = path[:paren]
            base = _UPLOAD_TS_RE.sub("", re.split(r"[\\/]", path)[-1]).strip()
            if base:
                fallback = base
            break
        text = text[m.end():]
    sk = _SKILL_BLOCK_RE.match(text)
    if sk:
        if fallback is None:
            fallback = html.unescape(sk.group(1)).strip() or None
        text = text[sk.end():]
    b = _QUEUE_BRACKET_RE.match(text)
    if b:
        text = text[b.end():]
        # The header contract follows the bracket line. If its wording ever
        # drifts and the markers stop matching, we degrade to naming from the
        # contract head (same visibility as before this fix), never crash.
        if text.startswith(_QUEUE_CONTRACT_START):
            end = text.find(_QUEUE_CONTRACT_END)
            if end >= 0:
                text = text[end + len(_QUEUE_CONTRACT_END):]
    text, answers = _ASK_ANSWER_RE.subn("", text, count=1)
    if answers:
        text = _NEXT_ANSWER_RE.sub(" · ", text)
    return strip_supervisor(text), fallback


def is_machine_derived_name(name) -> bool:
    """True when a stored display name is machine markup, not user text.

    Pre-fix sessions auto-named from the RAW first message stamped names like
    ``"<attached_files>\\n-…"`` or ``"[QUEUE ITEM | id=…"`` into their meta.
    Readers ignore such stored names and re-derive from the first user message
    instead (display-only; the file is not rewritten). A user rename could
    theoretically collide with these prefixes and be overridden — accepted.
    """
    if not isinstance(name, str):
        return False
    # "[Orbital memory]": a worker's memory reminder (a bookkeeping row)
    # named keyless interview and scan sessions before 2026-11-09.
    return (name.startswith("<attached_files>") or name.startswith("[QUEUE ITEM")
            or name.startswith("<use_skill ") or name.startswith("[Orbital memory]"))


# Spec 078 §5.4: the composer appends a quotes block under this heading when
# the user annotated the panel. It must match web/src/utils/annotations.ts
# QUOTES_HEADING byte for byte. Stripped from derived session names so a
# session reads as the user's own words, not the quoted file.
_QUOTES_HEADING = "Annotations - the user is pointing at these, answer about them:"


# Automation-fired sessions open with the trigger header stamped by
# agent_os/daemon_v2/trigger_manager.py (``_fire_trigger``) — keep in sync.
# The frontend classifier reads the same prefix (web/src/lib/sessionLabel.ts).
_TRIGGER_RE = re.compile(r"^\[Triggered by (schedule|file_watch) '")


def trigger_type_of(content) -> str | None:
    """``"schedule"`` / ``"file_watch"`` when a first user message is an
    automation's trigger header, else None (spec 066 §8, 4b)."""
    if not isinstance(content, str):
        return None
    m = _TRIGGER_RE.match(content)
    return m.group(1) if m else None


def _derive_name(content) -> str | None:
    """Derive a session display name from a user message's content.

    Machine prefixes (attachment block, queue wrapper) are stripped first so
    the name is the user's actual text; an attachment-only message falls back
    to the file's basename. Truncates to ``_NAME_MAX_LEN`` characters,
    word-boundary-aware, appending an ellipsis (``…``) when truncated.
    Returns ``None`` for content that is not a non-empty string (e.g.
    multimodal list content with no usable text).
    """
    if not isinstance(content, str):
        return None
    text, attachment_fallback = _strip_machine_prefixes(content)
    text = text.split("\n" + _QUOTES_HEADING, 1)[0]
    text = text.strip() or (attachment_fallback or "")
    if not text:
        return None
    if len(text) <= _NAME_MAX_LEN:
        return text
    # Truncate to the budget, then back up to the last word boundary so we
    # don't cut mid-word. Fall back to a hard cut if the first word is longer
    # than the budget.
    head = text[:_NAME_MAX_LEN]
    cut = head.rfind(" ")
    if cut > 0:
        head = head[:cut]
    head = head.rstrip()
    return head + "…"


def _splice_pending_cancellations(messages: list, pending_ids: set, content: str, now: str):
    """Place CANCELLED tool-result rows contiguously after each owning assistant.

    For every assistant ``tool_calls`` message owning one or more ``pending_ids``,
    insert a CANCELLED tool-result row for those ids immediately after the
    assistant's existing contiguous tool results — i.e. *before* any interleaved
    non-tool row (a lifecycle ``system`` echo, a ``meta`` resume marker, …).

    Operates on the FULL message list (meta rows included) so nothing is dropped.
    Pure reorder/insert: existing rows keep their order, cancellations are added
    in tool_calls *declaration* order (deterministic), and only ids that have an
    owning assistant here are inserted. Returns ``(new_messages, inserted)`` where
    ``inserted`` is the list of newly created cancellation dicts.
    """
    orphaned = set(pending_ids)
    if not orphaned:
        return messages, []
    inserted: list[dict] = []
    out: list[dict] = []
    n = len(messages)
    i = 0
    while i < n:
        msg = messages[i]
        out.append(msg)
        tcs = msg.get("tool_calls") if msg.get("role") == "assistant" else None
        if tcs:
            tc_ids = {tc.get("id", "") for tc in tcs if tc.get("id")}
            here = orphaned & tc_ids
            if here:
                # Carry over already-present sibling tool results, contiguous.
                j = i + 1
                while (j < n and messages[j].get("role") == "tool"
                       and messages[j].get("tool_call_id") in tc_ids):
                    out.append(messages[j])
                    j += 1
                for tc in tcs:
                    tid = tc.get("id", "")
                    if tid in here:
                        row = {
                            "role": "tool",
                            "content": content,
                            "tool_call_id": tid,
                            "source": "management",
                            "timestamp": now,
                        }
                        out.append(row)
                        inserted.append(row)
                orphaned -= here
                i = j
                continue
        i += 1
    return out, inserted


class Session:
    """Append-only conversation log backed by a JSONL file.

    Identity carries two values (see ``TASK/ACTIVE-session-and-queue-model.md``
    and ``TASK/INVESTIGATION-session-id-canonical-audit.md``):

    - ``session_uuid``: Format 2. The JSONL filename stem
      (``{sanitized_project_name}_{uuid4().hex[:8]}``). Used for file paths,
      ``tool-results/`` directories, and idempotency keys for the session-end
      routine. Always distinct across sessions, never user-facing.

    - ``session_id``: Format 1. The user-facing chat-thread identity (e.g.
      ``"default"``, ``"sess_research_openhuman"``). Stamped onto every message
      via ``append()``. Equality of this value is what the frontend uses to
      group messages into a chat thread and to draw session-boundary
      separators (``web/src/utils/chatTransform.ts``).

    For legacy JSONLs loaded via ``Session.load()`` there is no F1 in the
    file — the ``session_id`` field falls back to the filename stem (F2). This
    is the Option B compat layer per the F7 audit's Q5. Old messages already
    carry their F2 in their ``session_id`` field, and the frontend treats that
    field as an opaque equality key regardless of format.
    """

    def __init__(self, filepath: str):
        self._filepath = filepath
        self._messages: list[dict] = []
        self._lock = threading.Lock()
        # Strategy is selected by AGENT_OS_USE_SENTINEL_LOCK; default is
        # DirectFileLock on the JSONL data file itself (no `.lock` sentinel
        # artifact on disk). See agent_os/utils/file_lock.py.
        self._file_lock = session_lock(filepath)

        # Session identity. ``session_uuid`` is the JSONL filename stem (F2);
        # ``session_id`` is the user-facing chat id (F1) and is set explicitly
        # by ``Session.new``. For legacy sessions loaded via ``Session.load()``
        # there is no F1 in the JSONL, so we default ``session_id`` to the F2
        # stem as a compat fallback. The frontend treats it as an opaque
        # equality key either way.
        self.session_uuid: str = os.path.splitext(os.path.basename(filepath))[0]
        self.session_id: str = self.session_uuid
        # Seam 3 / Phase 4: how this session was born — "chat" (user-initiated)
        # or "queue" (minted by the QueueDispatcher per attempt). Set by new()
        # and recovered by load() from the session_start meta; legacy logs with
        # no origin meta default to "chat".
        self.origin: str = "chat"

        # Pending tool call tracking
        self.pending_tool_calls: set[str] = set()

        # Lifecycle flags
        self._paused: bool = False
        self._stopped: bool = False
        self._paused_for_approval: bool = False

        # Message injection queue — each item is (content, nonce)
        self._queue: list[tuple[str, str | None]] = []
        # In memory only, by nonce: what the composer needs to show and edit a
        # queued message (the typed words, its attachments). Never written.
        self._queue_meta: dict[str, dict] = {}

        # Deferred messages (lifecycle notifications buffered during tool execution)
        self._deferred_messages: list[dict] = []

        # Observer callbacks (sync only)
        self.on_append = None
        self.on_stream = None
        # Fired by the loop's mid-run queue drain with the list of non-empty
        # nonces just appended, so the manager can clear the FE "Waiting…"
        # lines (mirrors on_append/on_stream; wired at agent_manager alongside
        # them). Fault-isolated at the call site; None → no-op.
        self.on_queue_drained = None

        # Spec 112 A6: while set, every appended row that does not already
        # carry ``_kind`` is stamped with it. The loop sets
        # ``"memory_record"`` for the duration of the end-of-run record turn
        # so the chat renders those rows as a collapsed activity line and the
        # recap / reply badge / manager handoff skip them. Stamped BEFORE
        # ``on_append`` fires so the observer can filter on it.
        self.row_kind: str | None = None

        # Deferred session_start meta record. A session is a file on disk; the
        # file is not created until the first message. ``Session.new`` stashes
        # the session_start meta here, and the first physical write flushes it
        # as the first line (see ``_write_line``). None for loaded sessions.
        self._pending_meta: dict | None = None

        # Human-readable display label (TASK-session-naming-and-deletion.md).
        # Auto-derived from the first ``role: user`` message (truncated) and
        # user-editable via ``set_name``. Stored on the ``session_start`` meta
        # record so it lives in the single JSONL with no sidecar. ``None`` until
        # a name exists (e.g. headless sessions with no user message — DATA-1).
        # Display-only: never an identifier, never used for routing/lookup.
        self.name: str | None = None

        # Pinned-to-top flag (BACKLOG spec 067). Rides the SAME session_start
        # meta record as ``name`` — per-session, no sidecar, and carried
        # verbatim through stub-truncation rewrites by
        # ``_collect_meta_lines``. Display/ordering only: never an identifier,
        # never used for routing or lookup. Absent on every pre-067 log, which
        # reads as False — so there is no migration.
        self.pinned: bool = False

        # Pinned sub-agent target (BACKLOG spec 074). The slug of the worker
        # this chat session is pinned to (composer "Talking to" dropdown), or
        # None when the session talks to the management agent. Same
        # session_start-meta persistence as ``name``/``pinned``; absent on
        # every pre-074 log, which reads as unpinned — no migration.
        self.pinned_target: str | None = None

        # Spec 149: this conversation's model / thinking overrides per worker
        # slug (``{"claude-code": {"model": "opus", "effort": "high"}}``),
        # layered over Settings at dispatch. Same session_start-meta
        # persistence as ``pinned_target``; absent reads as none.
        self.sub_agent_params: dict[str, dict[str, str]] = {}
        # 2026-12-26: models belong to the session. ``manager_card_id`` is the
        # card Orbital's own agent runs on here (None = the global default)
        # once ``manager_card_set``; ``sub_agent_params_own`` says
        # ``sub_agent_params`` is this session's whole answer (a slug absent
        # follows Settings, not the project). Both are False on a log written
        # before this: such a session reads the project's
        # ``session_model_base`` (project_store.py).
        self.manager_card_set: bool = False
        self.manager_card_id: str | None = None
        self.sub_agent_params_own: bool = False
        # 2026-12-09: this conversation's permission mode per worker slug
        # (the agent's own mode id). Its own meta field, never inside
        # ``sub_agent_params``: an older build refuses unknown keys there.
        self.sub_agent_modes: dict[str, str] = {}
        # Spec 212: the account each worker runs on in this conversation
        # (``{slug: account_id}``), kept apart from ``sub_agent_params`` so
        # an older version's model pick never trips on it.
        self.sub_agent_accounts: dict[str, str] = {}

        # Automation kind (spec 066 §8, 4b): "schedule" / "file_watch" when the
        # session was fired by a trigger, else None. Stamped on the
        # session_start meta from the FIRST user message (the trigger header),
        # so it survives renames and compaction; legacy logs without the field
        # derive it from their first user message on load (no rewrite).
        # Display-only, like ``name``.
        self.trigger_type: str | None = None
        self._first_user_seen: bool = False

        # Rows loaded from disk with base64 images still inline (logs written
        # before the blob store, spec 066 phase 1b): ``id(row) -> row``.
        # Whole-file rewrites write these back exactly as they were — existing
        # data is never converted — while every other row stores its images
        # as blob references. Holding the row itself (not just its id) means
        # a recycled id can never make a NEW row look legacy. Pruned to the
        # live rows before each rewrite this class owns.
        self._legacy_inline_rows: dict[int, dict] = {}

        # Sub-agent thread registry (TASK-resume-persistence, piece 2).
        # handle -> {"session_id", "model", "last_used_at"}: the resume
        # identity of each sub-agent thread this session owns. The composite
        # key is (SessionKey, handle): this JSONL is SessionKey-scoped, the
        # map is per-handle. Persisted as ``event: sub_agent_thread`` meta
        # rows (last row wins on load) — same single-JSONL, no-sidecar rule
        # as ``name``. Governance settings are deliberately NOT here; they
        # resolve live at dispatch.
        self.sub_agent_threads: dict[str, dict] = {}
        # Spec 128: every ``sub_agent_thread`` row this session ever wrote,
        # per handle, in order — the resume map above keeps only the last.
        # A reset or an import starts a new thread; the earlier threads'
        # native logs stay known so a dispatch can point the next agent at
        # them. Metadata only, never conversation.
        self.sub_agent_thread_history: dict[str, list[dict]] = {}
        # Spec 156: a session forked from an edited message records where it
        # came from (``{"session_id": <parent>, "at": <edited row's
        # timestamp>}``) on its session_start meta. Display and the spec 128
        # path labels only; None for every other session.
        self.forked_from: dict | None = None
        # Spec 180: "Orbital chose this project" — ``"model"`` / ``"fallback"``
        # when the Workbench routed the send that created this session, None
        # otherwise or once the user opened the card (stored null). Display
        # only.
        self.routed_by: str | None = None
        # Spec 180: the last move into this project (``{"project_id", "at"}``)
        # on the session_start meta, else None. Display / bookkeeping only.
        self.moved_from: dict | None = None
        # Session worktree (2026-12-03): ``{"path", "branch", "orbital",
        # "base", "base_branch"}`` when this session works in a git worktree
        # instead of the project folder (``path`` is its working folder),
        # else None. Stamped once, when the first message creates the
        # session; an older build ignores the key and works in the project.
        self.worktree: dict | None = None
        # Supervisor mode: ``{"on", "told"}`` (agent/supervisor.py), None
        # for a session that never used it. An older build ignores the key.
        self.supervisor: dict | None = None
        # Spec 156 §5.4: handle -> ``{"from_session_id", "at_uuid"}`` from
        # ``event: sub_agent_fork`` meta rows (last row wins): the parent's
        # Claude Code session this fork's first spawn forks natively. Never a
        # resume record; a thread record for the handle supersedes it.
        self.sub_agent_forks: dict[str, dict] = {}

    @property
    def filepath(self) -> str:
        """The canonical session JSONL path (read-only)."""
        return self._filepath

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def new(
        cls,
        session_uuid: str,
        workspace: str,
        project_id: str = "",
        *,
        session_id: str | None = None,
        provider: str = "unknown",
        model: str = "unknown",
        sdk: str = "unknown",
        fallback_models: list[str] | None = None,
        origin: str = "chat",
    ) -> Session:
        """Create a fresh session.

        File at ``{workspace}/orbital/sessions/{session_uuid}.jsonl``.

        ``session_uuid`` is the Format-2 JSONL stem
        (``{sanitized_project_name}_{uuid4().hex[:8]}``). ``session_id`` is the
        Format-1 user-facing chat id; if omitted it defaults to ``session_uuid``
        (mirrors legacy behaviour where the two values were one and the same).

        Records identity (provider/model/sdk/fallback_models) as a
        ``role: meta`` line written as the very first line of the JSONL so
        post-mortem investigations can fingerprint which adapter served the
        session without inferring from error strings.
        """
        from agent_os.agent.project_paths import ProjectPaths
        sessions_dir = ProjectPaths(workspace).sessions_dir
        os.makedirs(sessions_dir, exist_ok=True)
        filepath = os.path.join(sessions_dir, f"{session_uuid}.jsonl")
        session = cls(filepath)
        session.session_uuid = session_uuid
        # Honour explicit F1 from caller; otherwise default to the F2 stem so
        # existing callers (and legacy tests) keep working unchanged. The
        # frontend treats the field as an opaque equality key in either form.
        session.session_id = session_id if session_id is not None else session_uuid
        session.origin = origin
        meta_record = {
            "role": "meta",
            "event": "session_start",
            "session_id": session.session_id,
            "session_uuid": session.session_uuid,
            "origin": origin,
            "provider": provider,
            "model": model,
            "sdk": sdk,
            "fallback_models": list(fallback_models) if fallback_models else [],
            "timestamp": _now(),
        }
        # Deferred creation: do NOT write the file here. A session is a file on
        # disk only once it has a first message — minting a Session object that
        # is never messaged must leave no on-disk trace. The session_start meta
        # is stashed and flushed as the first physical line by the first write
        # (see ``_write_line``). The meta record is identity metadata, not
        # conversation, so it is never added to self._messages and never
        # reaches the LLM via get_messages()/get_recent().
        session._pending_meta = meta_record
        return session

    @classmethod
    def load(cls, filepath: str) -> Session:
        """Read existing JSONL, rebuild in-memory state."""
        session = cls(filepath)
        with session._file_lock:
            skipped = 0
            stored_name: str | None = None
            with io.StringIO(read_text_lenient_raising(filepath)) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        logger.warning("Skipped corrupted JSONL line: %s", line[:100])
                        continue
                    # Meta records (session_start, model_swap, …) are identity
                    # metadata, not conversation — keep them out of in-memory
                    # message state so the sliding window never surfaces them
                    # to the LLM.
                    if msg.get("role") == "meta":
                        # The session_start meta carries the display name when
                        # it was set (auto or via rename). Capture it for the
                        # name backfill below.
                        if msg.get("event") == "session_start":
                            if msg.get("name") is not None:
                                stored_name = msg["name"]
                            # Origin recovered from meta; legacy logs predating
                            # the field keep the "chat" default set in __init__.
                            if msg.get("origin"):
                                session.origin = msg["origin"]
                            # Pin state (spec 067). Absent on every pre-067
                            # log → the False default in __init__ stands, so
                            # unpinned is the no-migration default.
                            if msg.get("pinned") is not None:
                                session.pinned = bool(msg["pinned"])
                            # Pinned worker target (spec 074). Same
                            # no-migration default: absent/null reads as None.
                            # A retired slug reads as its successor, in
                            # memory only (the file keeps the old one).
                            if msg.get("pinned_target"):
                                session.pinned_target = current_slug(msg["pinned_target"])
                            if isinstance(msg.get("sub_agent_params"), dict):
                                session.sub_agent_params = {
                                    str(slug): {str(k): str(v) for k, v in p.items() if v}
                                    for slug, p in msg["sub_agent_params"].items()
                                    if isinstance(p, dict)
                                }
                            if "manager_card_id" in msg:
                                session.manager_card_set = True
                                session.manager_card_id = msg["manager_card_id"] or None
                            session.sub_agent_params_own = (
                                msg.get("sub_agent_params_own") is True)
                            if isinstance(msg.get("sub_agent_modes"), dict):
                                session.sub_agent_modes = {
                                    str(slug): str(m)
                                    for slug, m in msg["sub_agent_modes"].items()
                                    if isinstance(m, str) and m
                                }
                            if isinstance(msg.get("sub_agent_accounts"), dict):
                                session.sub_agent_accounts = {
                                    str(slug): a
                                    for slug, a in msg["sub_agent_accounts"].items()
                                    if isinstance(a, str) and a
                                }
                            if msg.get("trigger_type"):
                                session.trigger_type = msg["trigger_type"]
                            if isinstance(msg.get("forked_from"), dict):
                                session.forked_from = dict(msg["forked_from"])
                            if msg.get("routed_by") in ("model", "agent", "fallback"):
                                session.routed_by = msg["routed_by"]
                            elif "routed_by" in msg:
                                session.routed_by = None
                            if isinstance(msg.get("moved_from"), dict):
                                session.moved_from = dict(msg["moved_from"])
                            if isinstance(msg.get("worktree"), dict) and isinstance(
                                    msg["worktree"].get("path"), str):
                                session.worktree = dict(msg["worktree"])
                            if isinstance(msg.get("supervisor"), dict):
                                session.supervisor = read_supervisor_state(msg["supervisor"])
                        elif msg.get("event") == "sub_agent_thread":
                            # Resume identity rows: append-only, last row per
                            # handle wins (TASK-resume-persistence).
                            if msg.get("handle") and msg.get("thread") == {}:
                                # Spec 230: retired by an edit in place. The
                                # cut-away native thread is no resume source
                                # and no source log; its older rows stay in
                                # the file so it is still known as Orbital's.
                                session.sub_agent_threads.pop(msg["handle"], None)
                                session.sub_agent_thread_history.pop(msg["handle"], None)
                            elif msg.get("handle") and isinstance(
                                    msg.get("thread"), dict):
                                session.sub_agent_threads[msg["handle"]] = (
                                    dict(msg["thread"])
                                )
                                session.sub_agent_thread_history.setdefault(
                                    msg["handle"], []).append(dict(msg["thread"]))
                        elif msg.get("event") == "sub_agent_fork":
                            if msg.get("handle") and msg.get("from_session_id"):
                                session.sub_agent_forks[msg["handle"]] = {
                                    "from_session_id": msg["from_session_id"],
                                    "at_uuid": msg.get("at_uuid") or None,
                                }
                        continue
                    session._messages.append(msg)

            if skipped > 0:
                logger.warning("Skipped %d corrupted lines during session load", skipped)

            # ── Spec 066 phase 1b: blob-referenced images ─────────────────
            # Images are stored in the blob store and the rows carry
            # references; put the data URLs back so the in-memory
            # conversation is exactly what it was when written. Rows that were
            # still written inline are remembered as legacy (see _row_line).
            session._messages = [
                session._hydrate_loaded_row(m) for m in session._messages
            ]
            # ── end spec 066 block ────────────────────────────────────────

            # Name resolution (display label):
            #   1. Stored name on the session_start meta wins (explicit rename
            #      or a previously persisted auto-name) — UNLESS it is machine
            #      markup stamped by the pre-strip auto-namer ("[QUEUE ITEM…",
            #      "<attached_files>…"), which is ignored and re-derived so
            #      legacy sessions heal without a migration.
            #   2. Otherwise derive lazily from the first user message — legacy
            #      sessions and meta-records-without-name. This is IN-MEMORY
            #      ONLY: we do NOT rewrite the JSONL on load (avoid touching
            #      every legacy file). It persists on the next append/rename.
            #   3. Else None (headless / no user message — DATA-1).
            if stored_name is not None and not is_machine_derived_name(stored_name):
                session.name = stored_name
            else:
                for m in session._messages:
                    if is_user_row(m):
                        derived = _derive_name(m.get("content"))
                        if derived is not None:
                            session.name = derived
                        break

            # Automation kind: the stored stamp wins; legacy logs derive it
            # from their first user message, in memory only (same rule as
            # the name backfill above).
            first_user = next(
                (m for m in session._messages if m.get("role") == "user"), None,
            )
            if first_user is not None:
                session._first_user_seen = True
                if session.trigger_type is None:
                    session.trigger_type = trigger_type_of(first_user.get("content"))

            # Rebuild pending_tool_calls
            all_tool_call_ids: set[str] = set()
            resolved_ids: set[str] = set()
            for msg in session._messages:
                if msg.get("role") == "assistant" and "tool_calls" in msg:
                    for tc in msg["tool_calls"]:
                        tc_id = tc.get("id", "")
                        if tc_id:
                            all_tool_call_ids.add(tc_id)
                elif msg.get("role") == "tool" and "tool_call_id" in msg:
                    resolved_ids.add(msg["tool_call_id"])
            session.pending_tool_calls = all_tool_call_ids - resolved_ids

            # Startup recovery: heal orphaned tool calls from interrupted sessions
            if session.pending_tool_calls:
                session._heal_orphaned_tool_calls()

        return session

    # ------------------------------------------------------------------
    # Message operations
    # ------------------------------------------------------------------

    def append(self, message: dict) -> None:
        """Add message to session. Writes to JSONL, tracks tool_calls, fires callback."""
        if "timestamp" not in message:
            message["timestamp"] = _now()

        if "session_id" not in message:
            # F1 user-facing chat id — read by the frontend at
            # ``web/src/utils/chatTransform.ts`` as an opaque equality key.
            message["session_id"] = self.session_id
        if "session_uuid" not in message:
            # F2 storage stem — debug-only field, never read by the frontend
            # for UI logic. Stamped for forensic clarity on the JSONL.
            message["session_uuid"] = self.session_uuid
        if self.row_kind is not None and "_kind" not in message:
            message["_kind"] = self.row_kind

        self._messages.append(message)

        # Auto-name on the FIRST user message. The name is a display label
        # derived by truncation (see ``_derive_name``); it is stored on the
        # session_start meta record so it persists with the JSONL. Only the
        # first user message sets it — later messages and renames don't.
        # Only the user's own row: a bookkeeping ``user`` row (a worker's
        # [Orbital memory] reminder, the record turn's ask) is not a title.
        meta_fields: dict = {}
        if self.name is None and is_user_row(message):
            derived = _derive_name(message.get("content"))
            if derived is not None:
                self.name = derived
                meta_fields["name"] = derived
        # The first user message also tells whether an automation fired this
        # session (spec 066 4b). Only the first one — a trigger header later
        # in a chat does not make it an automation session.
        if not self._first_user_seen and message.get("role") == "user":
            self._first_user_seen = True
            trigger_type = trigger_type_of(message.get("content"))
            if trigger_type is not None:
                self.trigger_type = trigger_type
                meta_fields["trigger_type"] = trigger_type
        if meta_fields:
            self._apply_meta_fields(**meta_fields)

        # Track tool_call IDs from assistant messages
        if message.get("role") == "assistant" and "tool_calls" in message:
            for tc in message["tool_calls"]:
                tc_id = tc.get("id", "")
                if tc_id:
                    self.pending_tool_calls.add(tc_id)

        # Fire observer BEFORE write so it can enrich the message (e.g., attach descriptions)
        if self.on_append is not None:
            try:
                self.on_append(message)
            except Exception:
                logger.exception("on_append callback failed")

        # Thread-safe + cross-process JSONL write (now includes any fields added by observer).
        # Images go to the blob store; the in-memory message keeps its data URL.
        self._write_line(self._row_line(message).encode("utf-8"))

    # ------------------------------------------------------------------
    # On-disk row form (spec 066 phase 1b)
    # ------------------------------------------------------------------

    def _orbital_dir(self) -> str:
        """``{workspace}/orbital`` — the sessions dir's parent."""
        return os.path.dirname(os.path.dirname(self._filepath))

    def _row_line(self, msg: dict) -> str:
        """One JSONL line for ``msg`` as it is stored on disk.

        Base64 images are written to the blob store and replaced by
        references (``blob_store.deinline_row_images``) — except rows that
        were loaded with their images inline, which are written back exactly
        as they were read. The in-memory ``msg`` is never modified.
        """
        if self._legacy_inline_rows.get(id(msg)) is not msg:
            msg = blob_store.deinline_row_images(msg, self._orbital_dir())
        return json.dumps(msg, ensure_ascii=False) + "\n"

    def _hydrate_loaded_row(self, msg: dict) -> dict:
        """In-memory form of a row read from disk: blob references become
        data URLs again (so the model sees what it saw when the row was
        written), and rows still carrying inline images are remembered as
        legacy so a rewrite leaves them untouched."""
        legacy = blob_store.has_inline_images(msg)
        msg = blob_store.rehydrate_row_images(msg, self._orbital_dir())
        if legacy:
            self._legacy_inline_rows[id(msg)] = msg
        return msg

    def _prune_legacy_rows(self) -> None:
        """Drop legacy entries for rows no longer in the conversation."""
        if not self._legacy_inline_rows:
            return
        live = {id(m) for m in self._messages}
        self._legacy_inline_rows = {
            k: v for k, v in self._legacy_inline_rows.items() if k in live
        }

    def _write_line(self, line_bytes: bytes) -> None:
        """Append one physical JSONL line under both locks.

        Deferred creation: if a session_start meta record is still pending
        (set by ``Session.new`` and not yet flushed), write it as the very
        first line of the file before this line. The file is created here by
        ``O_CREAT`` — it does not exist until the first write.
        """
        with self._lock:
            with self._file_lock:
                fd = os.open(self._filepath, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                try:
                    if self._pending_meta is not None:
                        meta_bytes = (
                            json.dumps(self._pending_meta, ensure_ascii=False) + "\n"
                        ).encode("utf-8")
                        os.write(fd, meta_bytes)
                        self._pending_meta = None
                    os.write(fd, line_bytes)
                finally:
                    os.close(fd)

    def append_tool_result(
        self,
        tool_call_id: str,
        result: str | list,
        meta: dict | None = None,
        context_limit: int | None = None,
    ) -> None:
        """Build and append a tool result message. Removes from pending set.

        If context_limit is provided and result is a string, caps the result
        at 30% of the context window. List content (multimodal) is not capped.
        """
        if context_limit is not None and isinstance(result, str):
            result = self._cap_tool_result(result, context_limit)
        msg: dict = {
            "role": "tool",
            "content": result,
            "tool_call_id": tool_call_id,
            "source": "management",
            "timestamp": _now(),
        }
        if meta is not None:
            msg["_meta"] = meta
        self.pending_tool_calls.discard(tool_call_id)
        self.append(msg)

    @staticmethod
    def _cap_tool_result(content: str, context_limit: int) -> str:
        """Truncate tool result if it exceeds 30% of the context window.

        - cap_chars: 30% of tokens * ~4 chars/token
        - hard_max: 400,000 chars absolute ceiling
        - min_preserve: 200 chars minimum (never truncate below this)
        - Truncates at last newline boundary within the cap
        """
        cap_chars = int(context_limit * 0.30 * 4)
        hard_max = 400_000
        min_preserve = 200

        cap = min(cap_chars, hard_max)
        cap = max(cap, min_preserve)

        if len(content) <= cap:
            return content

        # Find last newline within cap to avoid cutting mid-line
        truncation_point = content.rfind("\n", 0, cap)
        if truncation_point < min_preserve:
            truncation_point = cap

        omitted = len(content) - truncation_point
        return content[:truncation_point] + f"\n[truncated — {omitted} chars omitted]"

    def append_system(self, content: str) -> None:
        """Append a system message."""
        msg = {
            "role": "system",
            "content": content,
            "source": "management",
            "timestamp": _now(),
        }
        self.append(msg)

    def append_meta(self, event: str, **fields) -> None:
        """Append a ``role: meta`` lifecycle record to the JSONL.

        Used for events that describe the session's identity rather than its
        conversation — currently ``session_start`` (written by ``new()``) and
        ``model_swap`` (written by the agent loop on fallback rotation).

        Meta records are intentionally NOT added to ``self._messages`` so they
        never appear in ``get_messages()``/``get_recent()`` and therefore never
        reach the LLM. They are forensic-only: ``jq '.role == "meta"'`` over
        the JSONL is the canonical reader.
        """
        record = {
            "role": "meta",
            "event": event,
            "timestamp": _now(),
            **fields,
        }
        line_bytes = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        self._write_line(line_bytes)

    # ------------------------------------------------------------------
    # Sub-agent thread registry (resume persistence)
    # ------------------------------------------------------------------

    def set_sub_agent_thread(self, handle: str, *, session_id: str,
                             model: str | None = None,
                             background_loss: bool = False,
                             proc_pid: int | None = None,
                             proc_create_time: float | None = None,
                             rollout_path: str | None = None) -> None:
        """Record (or refresh) the resume identity of a sub-agent thread.

        Appends an ``event: sub_agent_thread`` meta row (the persistence) and
        updates the in-memory map. Called on each sub-agent completion that
        carries a thread id, so ``last_used_at`` stays current. The record
        carries thread-identity only — resume ``session_id`` and
        ``model`` (``model`` is display/debug metadata: which model last
        served the thread — NEVER consulted to drive resume; model resolves
        live from config at dispatch; AMENDS piece 2). Governance settings
        resolve live at dispatch and are never snapshotted here.

        ``background_loss`` (Piece 3 Part E): a teardown terminated this
        thread's live background work — the next resume's honesty clause
        briefs the orchestrator about the loss. The flag clears naturally on
        the next completed turn's record overwrite.
        """
        record = {
            "session_id": session_id,
            "model": model,
            "last_used_at": _now(),
        }
        if background_loss:
            record["background_loss"] = True
        if proc_pid is not None:
            # Piece 3 Part F: live-attachment anchor (pid + create_time is
            # PID-reuse-safe) — the resume backstop checks it before
            # attaching to this claude session id.
            record["proc_pid"] = proc_pid
            record["proc_create_time"] = proc_create_time
        if rollout_path is not None:
            # Codex thread (TASK-codex-appserver-transport): exact rollout
            # JSONL path from thread/start|resume — pre-checked before resume.
            record["rollout_path"] = rollout_path
        self.sub_agent_threads[handle] = record
        self.sub_agent_thread_history.setdefault(handle, []).append(dict(record))
        self.append_meta("sub_agent_thread", handle=handle, thread=record)

    def get_sub_agent_thread(self, handle: str) -> dict | None:
        """Return the persisted resume record for ``handle``, or None."""
        return self.sub_agent_threads.get(handle)

    # ------------------------------------------------------------------
    # Session naming (display label)
    # ------------------------------------------------------------------

    def set_name(self, name: str) -> None:
        """Set the session's display name (user rename) and persist it.

        Updates ``self.name`` in memory and writes the value onto the
        ``session_start`` meta record — the pending meta if the file does not
        exist yet, otherwise an in-place rewrite of the first meta line. The
        name is display-only and never affects routing or hydration.
        """
        self.name = name
        self._apply_meta_fields(name=name)

    def set_pinned(self, pinned: bool) -> None:
        """Pin/unpin this session to the top of the sidebar and persist it.

        Same mechanism as ``set_name`` — in-memory field plus a stamp on the
        ``session_start`` meta — because a pin is exactly the same KIND of
        per-session display state as the display label. Ordering only; it never
        affects routing or hydration.
        """
        self.pinned = bool(pinned)
        self._apply_meta_fields(pinned=self.pinned)

    def set_pinned_target(self, target: str | None) -> None:
        """Pin this chat session to a sub-agent (spec 074) and persist it.

        ``target`` is the worker's registry slug; ``None`` clears the pin
        (back to the management agent). Same session_start-meta mechanism as
        ``set_name``/``set_pinned`` — an explicit ``null`` on the meta line is
        how a cleared pin persists, and it loads back as None.
        """
        self.pinned_target = target if target else None
        self._apply_meta_fields(pinned_target=self.pinned_target)

    def set_routed_by(self, routed_by: str | None) -> None:
        """Spec 180: stamp (``"model"`` / ``"agent"`` (keyless: a signed-in agent
        routed it) / ``"fallback"``) or clear (None) the
        "Orbital chose this project" mark on the session_start meta. A clear
        persists as an explicit null, like a cleared pin."""
        self.routed_by = routed_by if routed_by in ("model", "agent", "fallback") else None
        if self.routed_by is None:
            self._apply_meta_fields(routed_by=None)
            return
        # 2026-12-17: ``auto_routed`` is the permanent half of the mark. The
        # ✦ (``routed_by``) is cleared when the user opens or moves the
        # session; the Workbench's arrivals list still needs to know that
        # 自动 placed it, so a stamp also writes this and a clear never
        # touches it. Additive: an older daemon ignores the key.
        self._apply_meta_fields(routed_by=self.routed_by, auto_routed=True)

    def set_worktree(self, worktree: dict | None) -> None:
        """Stamp the session's working folder (a git worktree) on the
        session_start meta. Only at creation: the choice is fixed once the
        session has its first message."""
        self.worktree = dict(worktree) if isinstance(worktree, dict) else None
        if self.worktree is not None:
            self._apply_meta_fields(worktree=self.worktree)

    def set_supervisor(self, state: dict) -> None:
        """Store supervisor mode's state on the session_start meta."""
        self.supervisor = read_supervisor_state(state)
        self._apply_meta_fields(supervisor=self.supervisor)

    def set_sub_agent_params(self, slug: str, params: dict[str, str]) -> None:
        """Spec 149: replace ``slug``'s conversation overrides (empty clears)
        and persist them on the session_start meta, beside the pin target."""
        updated = {k: dict(v) for k, v in self.sub_agent_params.items()}
        if params:
            updated[slug] = dict(params)
        else:
            updated.pop(slug, None)
        self.sub_agent_params = updated
        self._apply_meta_fields(sub_agent_params=updated)

    def own_sub_agent_params(self, params: dict[str, dict[str, str]]) -> None:
        """Make ``params`` this session's whole answer for every worker's
        model / thinking: from here on the project's picks do not reach it."""
        self.sub_agent_params = {s: dict(p) for s, p in params.items() if p}
        self.sub_agent_params_own = True
        self._apply_meta_fields(sub_agent_params=self.sub_agent_params,
                                sub_agent_params_own=True)

    def set_manager_card(self, card_id: str | None) -> None:
        """The card Orbital's own agent runs on in this session (None = the
        global default card, whatever it is at run time)."""
        self.manager_card_set = True
        self.manager_card_id = card_id or None
        self._apply_meta_fields(manager_card_id=self.manager_card_id)

    def set_sub_agent_mode(self, slug: str, mode: str | None) -> None:
        """This conversation's permission mode for ``slug`` (None clears),
        on the session_start meta beside ``sub_agent_params``."""
        updated = dict(self.sub_agent_modes)
        if mode:
            updated[slug] = str(mode)
        else:
            updated.pop(slug, None)
        if updated == self.sub_agent_modes:
            return
        self.sub_agent_modes = updated
        self._apply_meta_fields(sub_agent_modes=updated)

    def set_sub_agent_account(self, slug: str, account: str) -> None:
        """Spec 212: record the account ``slug`` runs on in this conversation
        on the session_start meta."""
        updated = dict(self.sub_agent_accounts)
        updated[slug] = account
        self.sub_agent_accounts = updated
        self._apply_meta_fields(sub_agent_accounts=updated)

    def set_pinned_target_and_account(self, target: str, slug: str,
                                      account: str) -> None:
        """Spec 212 §7.10: the pin and that agent's account in ONE meta
        write, so there is no partial success and no ordering between two
        requests."""
        accounts = dict(self.sub_agent_accounts)
        accounts[slug] = account
        self.pinned_target = target if target else None
        self.sub_agent_accounts = accounts
        self._apply_meta_fields(pinned_target=self.pinned_target,
                                sub_agent_accounts=accounts)

    def _apply_meta_fields(self, **fields) -> None:
        """Stamp arbitrary fields onto the session_start meta.

        If the file is not yet materialized, the meta is still pending — set the
        fields there so they land when the first write flushes it. Otherwise the
        meta is already the first physical line: rewrite it in place.

        Field-agnostic on purpose: ``name`` and ``pinned`` are two writers on
        ONE line, so giving each its own read-modify-write would let a rename
        and a pin issued close together clobber each other. Routing both through
        here keeps them behind the same ``_lock``/``_file_lock`` pair.
        """
        if self._pending_meta is not None:
            self._pending_meta.update(fields)
            return
        self._rewrite_meta_fields(**fields)

    def _rewrite_meta_fields(self, **fields) -> None:
        """Read-modify-write the session_start meta line to carry ``fields``.

        The JSONL is otherwise append-only; this is the one mutation of an
        existing line. Atomic via tmp-file + ``os.replace`` (same pattern as
        the stub-truncation rewrite). No-op if the file has no session_start
        meta line.
        """
        with self._lock:
            with self._file_lock:
                text = read_text_lenient(self._filepath)
                if text is None:
                    return
                lines = io.StringIO(text).readlines()

                changed = False
                for idx, raw in enumerate(lines):
                    stripped = raw.strip()
                    if not stripped:
                        continue
                    try:
                        rec = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("role") == "meta" and rec.get("event") == "session_start":
                        rec.update(fields)
                        lines[idx] = json.dumps(rec, ensure_ascii=False) + "\n"
                        changed = True
                        break
                if not changed:
                    return

                tmp_path = self._filepath + ".tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    f.writelines(lines)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, self._filepath)

    def get_messages(self) -> list[dict]:
        """Return full in-memory message list."""
        return list(self._messages)

    def get_recent(self, max_tokens: int, *,
                   exclude_kind=None, keep_tail_kind=None,
                   since_event: str | None = None) -> list[dict]:
        """Return recent messages fitting within token budget (newest first priority).

        Iterates backward, estimates tokens as len(str(msg))/4. Rows whose
        ``_kind`` is ``exclude_kind`` (one kind, or a set of kinds) are left
        out and do not count against the budget (spec 112: finished memory
        record turns; the tidy pass's row). Rows of ``keep_tail_kind`` at the
        very end of the session stay even if excluded: the record turn in
        progress, whose rows are always the tail. ``since_event`` (1130, the
        Memory session): the window starts at the latest row whose
        ``_meta.event`` is that event, so earlier runs are not replayed.
        """
        if exclude_kind is None:
            excluded: frozenset[str] = frozenset()
        elif isinstance(exclude_kind, str):
            excluded = frozenset({exclude_kind})
        else:
            excluded = frozenset(exclude_kind)
        result = []
        used_tokens = 0
        in_tail = keep_tail_kind is not None
        for msg in reversed(self.get_model_messages()):
            in_tail = in_tail and msg.get("_kind") == keep_tail_kind
            if not in_tail and excluded and msg.get("_kind") in excluded:
                continue
            est = estimate_message_tokens(msg)
            if used_tokens + est > max_tokens:
                break
            result.append(msg)
            used_tokens += est
            if since_event is not None:
                meta = msg.get("_meta")
                if isinstance(meta, dict) and meta.get("event") == since_event:
                    break
        result.reverse()
        return result

    def recent_activity(self) -> list[dict]:
        """Return last ~10 messages for approval context display."""
        filtered = [
            msg for msg in self._messages
            if msg.get("role") in ("user", "assistant") and msg.get("content")
        ]
        return filtered[-10:]

    # ------------------------------------------------------------------
    # Queue (user injection while loop runs)
    # ------------------------------------------------------------------

    def queue_message(self, content: str, *, nonce: str | None = None,
                      meta: dict | None = None) -> None:
        """Append to internal queue list as (content, nonce) tuple.

        ``meta`` (the typed words, the attachments) rides beside it in memory
        so the composer's queue block can rebuild and edit the message."""
        self._queue.append((content, nonce))
        if nonce:
            entry = dict(meta) if meta else {}
            entry.setdefault("queued_at", datetime.now(timezone.utc).isoformat())
            self._queue_meta[nonce] = entry

    def pop_queued_messages(self) -> list[tuple[str, str | None]]:
        """Return and clear queue. Each item is (content, nonce)."""
        queued = self._queue[:]
        self._queue.clear()
        self._queue_meta.clear()
        return queued

    def queued_meta(self, nonce: str) -> dict | None:
        """The composer meta a queued message was sent with, if any."""
        return self._queue_meta.get(nonce)

    def move_queued_to_front(self, nonce: str) -> bool:
        """Move the still-queued message ``nonce`` to the head of the queue
        (send now). False when it is no longer queued."""
        for idx, item in enumerate(self._queue):
            if item[1] == nonce:
                self._queue.insert(0, self._queue.pop(idx))
                return True
        return False

    def remove_queued_message(self, nonce: str) -> str | None:
        """Remove the queued ``(content, nonce)`` tuple matching ``nonce``.

        Returns the removed content, or ``None`` if no entry matched. Supports
        the ↑-dequeue / recall of a same-session queued message (spec 006
        §11d): the FE recalls a still-queued message into the composer and the
        server authoritatively reports whether it removed one.
        """
        for idx, (content, q_nonce) in enumerate(self._queue):
            if q_nonce == nonce:
                del self._queue[idx]
                self._queue_meta.pop(nonce, None)
                return content
        return None

    def list_queued(self) -> list[tuple[str, str | None]]:
        """Non-destructive copy of the queue (GET /pending recovery, §12 R3).

        Unlike ``pop_queued_messages`` this does not clear the queue — it is a
        read-only snapshot so a reconnecting client can rebuild the
        same-session waiting line without consuming the pending messages.
        """
        return list(self._queue)

    # ------------------------------------------------------------------
    # Deferred messages (lifecycle notifications during tool execution)
    # ------------------------------------------------------------------

    def defer_message(self, content: str, role: str = "system",
                      source: str = "daemon", meta: dict | None = None,
                      kind: str | None = None) -> None:
        """Queue a message for insertion after the current tool batch completes.

        Used for lifecycle notifications that must not interrupt tool execution.
        ``kind`` (spec 112) pre-stamps ``_kind`` on the row, since the append
        happens later, outside the record turn that owns the tag."""
        self._deferred_messages.append({
            "role": role,
            "content": content,
            "source": source,
            "timestamp": _now(),
            **({"_meta": meta} if meta else {}),
            **({"_kind": kind} if kind else {}),
        })

    def pop_deferred_messages(self) -> list[dict]:
        """Pop all deferred messages. Called by the loop after tool batch completes."""
        msgs = list(self._deferred_messages)
        self._deferred_messages.clear()
        return msgs

    # ------------------------------------------------------------------
    # Lifecycle flags
    # ------------------------------------------------------------------

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False
        # Note: _paused_for_approval is reset by loop.run() after the guard check

    def stop(self) -> None:
        self._stopped = True

    def is_paused(self) -> bool:
        return self._paused

    def is_stopped(self) -> bool:
        return self._stopped

    # ------------------------------------------------------------------
    # Tool result guard
    # ------------------------------------------------------------------

    def has_result_for(self, tool_call_id: str) -> bool:
        """Return True if a tool result already exists for this tool_call_id."""
        return tool_call_id not in self.pending_tool_calls

    def _persist_cancellations_adjacent(self, content: str) -> list[dict]:
        """Insert CANCELLED results for all pending tool calls adjacent to their
        originating assistant's tool block, persisted to disk with meta rows
        preserved. Returns the inserted message dicts ([] if nothing was placed).

        Reads the FULL on-disk content (not ``self._messages``) so meta rows
        (session_start, sub_agent_thread) are never dropped — a meta-stripped
        rewrite was the latent bug here. The caller MUST hold ``self._file_lock``
        (and ``self._lock`` for a mid-session write); ``load()`` already holds the
        file lock when it heals.
        """
        pending = set(self.pending_tool_calls)
        if not pending or not os.path.exists(self._filepath):
            return []
        full: list[dict] = []
        with io.StringIO(read_text_lenient_raising(self._filepath)) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    full.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning("Skipped corrupted JSONL line during cancel-splice")
        # Cancel exactly the ids genuinely unresolved ON DISK (declared by some
        # assistant, no result yet) that we also intend to cancel. Reading truth
        # from `full` rather than trusting self.pending_tool_calls makes this
        # idempotent: it can never double-insert a result for an already-resolved
        # id, nor act on an id with no owning assistant (memory/disk desync).
        declared: set = set()
        resolved: set = set()
        for m in full:
            role = m.get("role")
            if role == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    if tc.get("id"):
                        declared.add(tc["id"])
            elif role == "tool" and m.get("tool_call_id"):
                resolved.add(m["tool_call_id"])
        effective = pending & (declared - resolved)
        if not effective:
            return []
        new_full, inserted = _splice_pending_cancellations(full, effective, content, _now())
        if not inserted:
            return []
        # Atomic JSONL rewrite (same pattern as stub truncation / heal).
        tmp_path = self._filepath + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            for msg in new_full:
                f.write(json.dumps(msg, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, self._filepath)
        # Rows were re-read from disk, so they carry blob references where
        # images were stored out of line — hydrate them like load() does.
        self._legacy_inline_rows = {}
        self._messages = [
            self._hydrate_loaded_row(m) for m in new_full if m.get("role") != "meta"
        ]
        self.pending_tool_calls -= {m["tool_call_id"] for m in inserted}
        return inserted

    def resolve_pending_tool_calls(self) -> None:
        """Inject CANCELLED for all orphaned tool_call IDs, placed contiguously
        after their assistant's tool block (so strict providers don't 400 on a
        tool result that doesn't follow its tool_calls) and persisted to disk
        with meta rows preserved.
        """
        if not self.pending_tool_calls:
            return
        with self._lock:
            with self._file_lock:
                inserted = self._persist_cancellations_adjacent(
                    "CANCELLED: This tool call was not executed."
                )
        # WS-activity parity: notify observers of the inserted rows outside the
        # locks (on_append may broadcast). Persisted order is already correct.
        for msg in inserted:
            if self.on_append is not None:
                try:
                    self.on_append(msg)
                except Exception:
                    logger.exception("on_append callback failed")

    def _heal_orphaned_tool_calls(self) -> None:
        """Insert CANCELLED results adjacent to originating assistant messages.

        Called during load() (under the file lock) when pending_tool_calls is
        non-empty (crash/kill scenario). Delegates placement to the shared
        ``_persist_cancellations_adjacent``, which preserves meta rows
        (session_start, sub_agent_thread) — a meta-stripped rewrite was the prior
        bug — and keeps the distinct crash-recovery wording.
        """
        if not self.pending_tool_calls:
            return
        inserted = self._persist_cancellations_adjacent(
            "CANCELLED: This tool call was not executed (session interrupted)."
        )
        if inserted:
            logger.warning(
                "Session %s: healed %d orphaned tool calls from interrupted session",
                self.session_uuid, len(inserted),
            )

    # ------------------------------------------------------------------
    # Streaming observer
    # ------------------------------------------------------------------

    def notify_stream(self, chunk) -> None:
        """If on_stream is set, call it with chunk."""
        if self.on_stream is not None:
            self.on_stream(chunk)

    # ------------------------------------------------------------------
    # Meta record preservation (JSONL rewrite helper)
    # ------------------------------------------------------------------

    def _collect_meta_lines(self) -> list[str]:
        """Raw ``role: meta`` JSONL lines currently on disk (file order),
        prefixed by a still-pending session_start if one exists.

        Rewrite paths (stub truncation, the cancellation splice) regenerate the file from
        ``self._messages``, which deliberately excludes meta records — without
        this carry-over the first rewrite erases session identity
        (``session_start``) and the worker tag (``session_kind``), which is
        what leaked fanout worker sessions into the sidebar. Caller must hold
        ``self._lock`` + ``self._file_lock``.
        """
        lines: list[str] = []
        if self._pending_meta is not None:
            lines.append(json.dumps(self._pending_meta, ensure_ascii=False) + "\n")
        for raw in (read_text_lenient(self._filepath) or "").split("\n"):
            raw_s = raw.strip()
            if not raw_s:
                continue
            try:
                rec = json.loads(raw_s)
            except json.JSONDecodeError:
                continue
            if rec.get("role") == "meta":
                lines.append(raw_s + "\n")
        return lines

    # ------------------------------------------------------------------
    # Tool result lifecycle
    # ------------------------------------------------------------------

    def replace_tool_results_with_stubs(self, stubs: dict[str, str]) -> None:
        """Replace tool result content for given call_ids with stub text.

        Marks replaced messages with _stubbed=True so they are not
        re-processed on subsequent iterations.
        Atomic file replacement: write tmp, fsync, os.replace.
        """
        if not stubs:
            return

        changed = False
        for msg in self._messages:
            if msg.get("role") == "tool" and msg.get("tool_call_id") in stubs:
                msg["content"] = stubs[msg["tool_call_id"]]
                msg["_stubbed"] = True
                changed = True

        if not changed:
            return

        # Atomic JSONL rewrite (compaction itself is append-only since spec 086)
        self._prune_legacy_rows()
        tmp_path = self._filepath + ".tmp"
        with self._lock:
            with self._file_lock:
                meta_lines = self._collect_meta_lines()
                with open(tmp_path, "w", encoding="utf-8") as f:
                    for line in meta_lines:
                        f.write(line)
                    for msg in self._messages:
                        f.write(self._row_line(msg))
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, self._filepath)
                self._pending_meta = None

    # ------------------------------------------------------------------
    # Compaction support (spec 086: append-only)
    # ------------------------------------------------------------------
    #
    # Compaction never rewrites the file. It appends one marker row (the
    # summary, ``_compaction: True``) that says where the model's history
    # resumes, counted back from the marker's own position:
    #   ``_compaction_keep``   — the N rows right before the marker stay in
    #                            the model's view (the kept tail);
    #   ``_compaction_pinned`` — offsets of older rows carried verbatim after
    #                            the summary (the current turn's user messages).
    # ``self._messages`` stays the full on-disk history, so the chat route and
    # the rewrite paths above (stub supersession, cancellation splice) see and
    # keep every row. Relative offsets survive both: neither inserts a row
    # between a marker and the tail it keeps. Markers written by older versions
    # carry no ``_compaction_keep``; they already sit at the top of a file whose
    # earlier rows are gone, so their view is the whole list, exactly as before.

    def _model_view(self) -> tuple[list[int], int]:
        """Positions in ``self._messages`` of the history the model sees, and
        how many of them lead the view out of file order (marker + pinned)."""
        msgs = self._messages
        for m in range(len(msgs) - 1, -1, -1):
            row = msgs[m]
            if not row.get("_compaction"):
                continue
            keep = row.get("_compaction_keep")
            if not isinstance(keep, int):
                break  # pre-086 marker: the file itself is the view
            keep = max(0, min(keep, m))
            pinned = [m - o for o in row.get("_compaction_pinned") or []
                      if isinstance(o, int) and keep < o <= m]
            # Older markers inside the kept tail are superseded: this summary
            # was written with them in view, so it already covers them.
            kept = [i for i in range(m - keep, m) if not msgs[i].get("_compaction")]
            return [m, *pinned, *kept, *range(m + 1, len(msgs))], 1 + len(pinned)
        return list(range(len(msgs))), 0

    def get_model_messages(self) -> list[dict]:
        """The model-facing history: the latest compaction summary, the rows
        it pinned and kept, and everything appended after it."""
        return [self._messages[i] for i in self._model_view()[0]]

    def _compact(self, summary_message: dict, split_index: int,
                 pinned: list[int] | None = None) -> None:
        """Summarize ``get_model_messages()[:split_index]``, append-only.

        ``pinned`` are indices into that same view, before ``split_index``,
        of rows the model keeps verbatim after the summary. Appends the marker
        through ``append()``, so observers (the live chat) see it like any row.
        """
        view, lead = self._model_view()
        at = len(self._messages)  # where the marker lands
        # Kept rows still in the previous marker's lead (its pinned rows) are
        # not contiguous with the rest of the tail: carry them as pinned too.
        carried = set(pinned or []) | set(range(split_index, lead))
        tail_start = max(split_index, lead)
        keep_from = view[tail_start] if tail_start < len(view) else at
        marker = dict(summary_message)
        marker["_compaction_keep"] = at - keep_from
        marker["_compaction_pinned"] = [at - view[i] for i in sorted(carried)
                                        if i < len(view) and view[i] < keep_from
                                        and not self._messages[view[i]].get("_compaction")]
        self.append(marker)


# ---------------------------------------------------------------------------
# Spec 156 / 230: cut a session's log at a user message (fork, edit in place)
# ---------------------------------------------------------------------------


# Under the sessions folder: a whole copy of a log per edit in place
# (``{stem}.{UTC}.jsonl``). Not listed by any version (listing is not recursive).
REWOUND_DIRNAME = ".rewound"


class ForkError(Exception):
    """The fork cannot be cut; ``code`` is the route's error detail."""

    code = "fork_failed"


class ForkMessageNotFound(ForkError):
    code = "message_not_found"


class ForkMessageNotEditable(ForkError):
    code = "message_not_editable"


class ForkHeld(ForkError):
    """A request's chat before Start: a fork would not be read-only."""

    code = "request_not_started"


class ForkSessionRunning(ForkError):
    """The parent's manager or a worker turn is running (spec 156 §5.3)."""

    code = "session_running"


class ForkCut:
    """A parent log split at a user row (file order), or kept whole.

    ``start_meta``: the parent's session_start (None for a legacy log);
    ``threads``: its latest ``sub_agent_thread`` record per handle (the
    native session that holds every prompt, before and after the cut); ``kept``:
    every conversation row before the cut row, as stored on disk;
    ``edited``: the cut row (None: no cut); ``after``: the conversation rows
    after it."""

    def __init__(self, start_meta, threads, kept, edited, after):
        self.start_meta: dict | None = start_meta
        self.threads: dict[str, dict] = threads
        self.kept: list[dict] = kept
        self.edited: dict | None = edited
        self.after: list[dict] = after


def _log_lines(text: str) -> list[str]:
    """The physical lines of a session log. Split on newlines only, as
    ``Session.load`` reads it: ``str.splitlines`` also breaks at U+2028 and
    the like, which rows store unescaped, and would lose such a row."""
    return text.split("\n")


def cut_for_fork(text: str, at: str | None) -> ForkCut:
    """Split a parent JSONL at its first user row stamped ``at``; None keeps
    every row.

    Raises ``ForkMessageNotFound`` when no user row carries that timestamp.
    Rows are parsed from the on-disk form (image blob references stay
    references); corrupted lines are skipped as ``Session.load`` skips them.
    """
    start_meta: dict | None = None
    threads: dict[str, dict] = {}
    kept: list[dict] = []
    after: list[dict] = []
    edited: dict | None = None
    for line in _log_lines(text):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        if row.get("role") == "meta":
            if row.get("event") == "session_start" and start_meta is None:
                start_meta = row
            elif (row.get("event") == "sub_agent_thread"
                    and row.get("handle") and isinstance(row.get("thread"), dict)):
                threads[row["handle"]] = dict(row["thread"])
            continue
        if edited is not None:
            after.append(row)
        elif at is not None and row.get("role") == "user" and row.get("timestamp") == at:
            edited = row
        else:
            kept.append(row)
    if at is not None and edited is None:
        raise ForkMessageNotFound(f"no user message at {at!r}")
    return ForkCut(start_meta, threads, kept, edited, after)


def check_editable(row: dict) -> None:
    """Raise ``ForkMessageNotEditable`` for an automation's trigger row or a
    queue item: the user did not write those."""
    content = row.get("content")
    if trigger_type_of(content) is not None or (
            isinstance(content, str) and content.startswith("[QUEUE ITEM")):
        raise ForkMessageNotEditable("an automation or queue message cannot be edited")


def rewound_session_lines(text: str, cut: ForkCut,
                          fork_rows: list[dict] | None = None) -> list[str]:
    """Spec 230: the log of a session cut in place before ``cut.edited``.

    One ordered walk: every meta row stays where it stands (so
    ``session_start`` stays first) except the ``sub_agent_fork`` rows of an
    earlier edit, every conversation row before the cut stays, every one from
    it on goes. Kept rows are their stored lines. Then an empty
    ``sub_agent_thread`` record per handle that had one (its native thread
    remembers the removed turns) and the new ``sub_agent_fork`` rows.

    ``session_start`` is ``cut.start_meta`` with ``pinned_target`` = the
    edited row's target."""
    edited = cut.edited
    target = edited.get("target")
    target = target if isinstance(target, str) and target else None
    lines: list[str] = []
    saw_start = past_cut = False
    for raw in _log_lines(text):
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        if not isinstance(row, dict):
            if not past_cut:
                lines.append(line + "\n")
            continue
        if row.get("role") == "meta":
            if row.get("event") == "sub_agent_fork":
                continue
            if row.get("event") == "session_start" and not saw_start:
                saw_start = True
                if row != cut.start_meta or row.get("pinned_target") != target:
                    line = json.dumps({**cut.start_meta, "pinned_target": target},
                                      ensure_ascii=False)
            lines.append(line + "\n")
            continue
        if row.get("role") == "user" and row.get("timestamp") == edited.get("timestamp"):
            past_cut = True
        if not past_cut:
            lines.append(line + "\n")
    for handle, record in cut.threads.items():
        if record:
            lines.append(json.dumps(
                {"role": "meta", "event": "sub_agent_thread", "handle": handle,
                 "thread": {}}, ensure_ascii=False) + "\n")
    for row in fork_rows or ():
        lines.append(json.dumps(row, ensure_ascii=False) + "\n")
    return lines


def fork_session_lines(cut: ForkCut, *, session_uuid: str, name: str | None,
                       parent_session_id: str, at: str | None,
                       fork_rows: list[dict] | None = None) -> list[str]:
    """The fork's JSONL lines: a fresh session_start, the kept rows re-stamped
    with the fork's identity (every other field unchanged, so ``_meta``,
    ``_kind``, compaction offsets, blob references, timestamps and nonces
    survive), then the ``sub_agent_fork`` rows. No parent meta row is ever
    copied: two sessions must never resume one native worker session.
    ``at`` None is a fork of the whole chat."""
    parent = cut.start_meta or {}
    meta: dict = {
        "role": "meta",
        "event": "session_start",
        "session_id": session_uuid,
        "session_uuid": session_uuid,
        "origin": "chat",
        "provider": parent.get("provider", "unknown"),
        "model": parent.get("model", "unknown"),
        "sdk": parent.get("sdk", "unknown"),
        "fallback_models": list(parent.get("fallback_models") or []),
        "timestamp": _now(),
    }
    if name:
        meta["name"] = name
    meta["pinned_target"] = parent.get("pinned_target") or None
    if isinstance(parent.get("sub_agent_params"), dict) and parent["sub_agent_params"]:
        meta["sub_agent_params"] = parent["sub_agent_params"]
    for key in ("manager_card_id", "sub_agent_params_own"):
        if key in parent:
            meta[key] = parent[key]
    if isinstance(parent.get("sub_agent_modes"), dict) and parent["sub_agent_modes"]:
        meta["sub_agent_modes"] = parent["sub_agent_modes"]
    # Spec 212: a fork goes on with its parent's accounts.
    if isinstance(parent.get("sub_agent_accounts"), dict) and parent["sub_agent_accounts"]:
        meta["sub_agent_accounts"] = dict(parent["sub_agent_accounts"])
    # A fork goes on working where its parent worked (the same worktree).
    if isinstance(parent.get("worktree"), dict):
        meta["worktree"] = dict(parent["worktree"])
    if isinstance(parent.get("supervisor"), dict):
        meta["supervisor"] = read_supervisor_state(parent["supervisor"])
    meta["forked_from"] = {"session_id": parent_session_id, "at": at or _now()}
    lines = [json.dumps(meta, ensure_ascii=False) + "\n"]
    for row in cut.kept:
        lines.append(json.dumps(
            {**row, "session_id": session_uuid, "session_uuid": session_uuid},
            ensure_ascii=False) + "\n")
    for row in fork_rows or ():
        lines.append(json.dumps(row, ensure_ascii=False) + "\n")
    return lines


def write_new_session_file(sessions_dir: str, session_uuid: str,
                           lines: list[str]) -> str:
    """Write a whole new session log (``replace_session_file``). Refuses to
    replace an existing log."""
    os.makedirs(sessions_dir, exist_ok=True)
    final = os.path.join(sessions_dir, f"{session_uuid}.jsonl")
    if os.path.exists(final):
        raise FileExistsError(final)
    replace_session_file(final, lines)
    return final


def replace_session_file(final: str, lines: list[str]) -> None:
    """Write a session log atomically: a temp file in the sessions dir (its
    name does not end in ``.jsonl``, so a leftover is never listed), fsynced,
    then ``os.replace`` onto ``final``. ``final`` is the old log or the new
    one, never a part."""
    tmp = os.path.join(os.path.dirname(final), f".{os.path.basename(final)}.fork-tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            fh.writelines(lines)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def persist_user_row(session: Session, content: str,
                     nonce: str | None = None,
                     row_meta: dict | None = None) -> dict:
    """THE single writer of an injected user message (bug #59).

    Whoever injects a user message persists it — right there, synchronously,
    before anything that can fail. ``AgentLoop.run()`` deliberately does NOT
    append an initial message: it resumes from a session that already contains
    one. Two writers coordinated by a flag is how double-append ships, so
    there is exactly one, and it is this function.

    Callers today: the auto-start branches of
    ``AgentManager.inject_message`` / ``start_agent``
    (``agent_os/daemon_v2/agent_manager.py``) and
    ``NativeWorkerAdapter.send`` (``agent_os/daemon_v2/native_worker.py``).

    ``session.append`` writes the JSONL line immediately (creating the file
    and flushing the deferred ``session_start`` meta on the first write), so
    the message is durable the moment this returns — not once a loop task
    gets its first execution slice.

    ``nonce`` must ride the row: it is the dedup key the frontend matches its
    optimistic bubble against, and downstream consumers read it off the
    persisted message (``agent/providers/openai_compat.py``). Falsy nonces are
    omitted rather than stored as empty strings, matching the previous
    ``AgentLoop.run()`` behaviour byte for byte.

    ``row_meta`` is stored as the row's ``_meta`` (spec 230: ``retry``),
    which no provider is sent.

    Returns the appended message dict (already enriched by ``append`` with
    timestamp / session ids / any ``on_append`` observer fields).
    """
    message: dict = {
        "role": "user",
        "content": content,
        "source": "user",
    }
    if nonce:
        message["nonce"] = nonce
    if row_meta:
        message["_meta"] = dict(row_meta)
    session.append(message)
    return message


# ---------------------------------------------------------------------------
# Spec 180: move a session to another project
# ---------------------------------------------------------------------------

SESSION_MOVED_EVENT = "session_moved"

# Resume records are never carried across a move (fork's rule): every worker
# in the destination starts a fresh thread with cwd = the new folder.
_MOVE_DROPPED_META_EVENTS = frozenset({"sub_agent_thread", "sub_agent_fork"})


def _rewrite_transcript_paths(meta, rewrite) -> tuple[dict, bool]:
    """``_meta`` with every ``transcript_path`` (top level, or inside a list
    of dicts such as a fanout join's tasks) mapped through ``rewrite``."""
    changed = False
    out = dict(meta)
    path = out.get("transcript_path")
    if isinstance(path, str):
        new = rewrite(path)
        if new and new != path:
            out["transcript_path"] = new
            changed = True
    for key, value in list(out.items()):
        if isinstance(value, list) and any(isinstance(v, dict) and "transcript_path" in v
                                           for v in value):
            items = []
            for v in value:
                if isinstance(v, dict) and isinstance(v.get("transcript_path"), str):
                    new = rewrite(v["transcript_path"])
                    if new and new != v["transcript_path"]:
                        v = {**v, "transcript_path": new}
                        changed = True
                items.append(v)
            out[key] = items
    return out, changed


def transcript_paths_in(text: str) -> list[str]:
    """Every ``transcript_path`` the rows of a session log name, first-seen
    order (the sub-agent transcripts a move copies)."""
    seen: list[str] = []

    def note(path: str) -> str:
        if path not in seen:
            seen.append(path)
        return path

    for line in text.splitlines():
        line = line.strip()
        if not line or '"transcript_path"' not in line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        meta = row.get("_meta") if isinstance(row, dict) else None
        if isinstance(meta, dict):
            _rewrite_transcript_paths(meta, note)
    return seen


def image_blob_refs_in(text: str) -> list[tuple[str, str]]:
    """``(sha256, ext)`` of every image blob the rows of a session log name."""
    from agent_os.agent.blob_store import META_KEY
    refs: list[tuple[str, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or META_KEY not in line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        meta = row.get("_meta") if isinstance(row, dict) else None
        if not isinstance(meta, dict):
            continue
        for ref in meta.get(META_KEY) or ():
            if (isinstance(ref, dict) and isinstance(ref.get("sha256"), str)
                    and isinstance(ref.get("ext"), str)):
                pair = (ref["sha256"], ref["ext"])
                if pair not in refs:
                    refs.append(pair)
    return refs


def move_session_lines(text: str, *, moved_from: dict, move_row: dict | None,
                       rewrite_transcript=None, session_uuid: str = "",
                       keep_worktree: bool = False) -> list[str]:
    """The destination log of a move (spec 180 §5.4 step 4).

    * ``session_start`` copied whole (every key survives), minus
      ``routed_by`` and ``worktree`` (kept with ``keep_worktree``), plus
      ``moved_from``; a legacy log without one gets a minimal one;
    * every conversation row and every other meta row VERBATIM (the stored
      line itself), except that a row naming a sub-agent transcript has its
      ``transcript_path`` mapped through ``rewrite_transcript``;
    * no ``sub_agent_thread`` / ``sub_agent_fork`` rows;
    * ``move_row`` (if given) last.

    A line that is not valid JSON is kept as it is (``Session.load`` skips it
    the same way in either project)."""
    lines: list[str] = []
    saw_start = False
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError:
            lines.append(stripped + "\n")
            continue
        if not isinstance(row, dict):
            lines.append(stripped + "\n")
            continue
        if row.get("role") == "meta":
            event = row.get("event")
            if event == "session_start" and not saw_start:
                saw_start = True
                # ``worktree``: kept only when the new project is the same
                # place in the worktree's repository (the move refuses any
                # other worktree session). Dropped, the session works in its
                # new project's folder; the worktree is never removed here.
                dropped = ("routed_by",) if keep_worktree else ("routed_by", "worktree")
                start = {k: v for k, v in row.items() if k not in dropped}
                start["moved_from"] = dict(moved_from)
                lines.append(json.dumps(start, ensure_ascii=False) + "\n")
                continue
            if event in _MOVE_DROPPED_META_EVENTS:
                continue
            lines.append(stripped + "\n")
            continue
        meta = row.get("_meta")
        if rewrite_transcript is not None and isinstance(meta, dict):
            new_meta, changed = _rewrite_transcript_paths(meta, rewrite_transcript)
            if changed:
                lines.append(json.dumps({**row, "_meta": new_meta},
                                        ensure_ascii=False) + "\n")
                continue
        lines.append(stripped + "\n")
    if not saw_start:
        lines.insert(0, json.dumps({
            "role": "meta", "event": "session_start",
            "session_id": session_uuid, "session_uuid": session_uuid,
            "origin": "chat", "timestamp": _now(),
            "moved_from": dict(moved_from),
        }, ensure_ascii=False) + "\n")
    if move_row is not None:
        lines.append(json.dumps(move_row, ensure_ascii=False) + "\n")
    return lines


def read_session_start(path: str) -> dict | None:
    """The ``session_start`` meta of a log, read from its head, else None."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for _ in range(20):
                raw = fh.readline()
                if not raw:
                    break
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and rec.get("role") == "meta" \
                        and rec.get("event") == "session_start":
                    return rec
    except OSError:
        return None
    return None
