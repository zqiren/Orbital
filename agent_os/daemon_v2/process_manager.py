# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sub-agent output -> transcript bridge.

Consumes adapter output streams and writes to per-agent transcript files.
v5: ProcessManager never writes role=agent to the management session.
"""

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4

from agent_os.agent.context import OWN_AGENT_KIND
from agent_os.agent.transports.base import TransportEvent, transport_event_to_chunk
from agent_os.daemon_v2.activity_translator import worker_display_meta
from agent_os.daemon_v2.session_live import plan_of_chunk
from agent_os.daemon_v2.sub_agent_transcript import SubAgentTranscript

logger = logging.getLogger(__name__)

# Spec 100: worker chunks whose detail is shown live in the chat capsule and
# kept on the transcript row. Display-only: none of it reaches the manager.
_WORKER_DISPLAY_CHUNKS = ("tool_activity", "tool_result", "thinking")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _count_subagent_turn(handle: str, cause, self_turn: bool, usage) -> None:
    """Spec 207: one telemetry count per sub-agent reply that ended.

    Every structured transport's ``turn_complete`` crosses ``consume()``, so
    this one call covers Claude Code, Codex, ACP and Pi. ``stopped`` is the
    user stopping the worker, not a reply, and is not counted. A missing or
    unknown cause is counted the way ``consume()`` routes it (an error, or a
    success for a self-initiated turn). Only the handle (bucketed to an
    allowlisted slug at rollup), the cause and the agent's own token counts
    are recorded. NEVER raises: telemetry must not touch the turn's routing.
    """
    try:
        if cause == "stopped":
            return
        if cause not in ("success", "error", "interrupted"):
            cause = "success" if self_turn and cause is None else "error"
        fields: dict = {"agent": handle, "cause": cause}
        if isinstance(usage, dict):
            tokens_in, tokens_out = usage.get("in"), usage.get("out")
            if all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
                   for v in (tokens_in, tokens_out)):
                fields["usage"] = {"in": tokens_in, "out": tokens_out}
        from agent_os import telemetry

        telemetry.emit("subagent_turn", fields)
        if cause == "success":
            # Same meaning as the ledger's latch: a turn happened, inside a
            # session. Lets an install that only uses ACP/Pi agents activate.
            telemetry.latch("first_turn")
            telemetry.latch("first_session")
    except Exception:  # noqa: BLE001 — telemetry never affects the product
        logger.debug("subagent_turn telemetry failed for %s", handle, exc_info=True)


@dataclass
class _OwnAgentRun:
    """One running agent a worker started itself (spec 241): one card."""

    handle: str
    dispatch_id: str
    initiator: str
    transcript: SubAgentTranscript
    #: The tool call that started it and its own tool calls: a background job
    #: one of them started is work this card already shows.
    calls: set = field(default_factory=set)


class ProcessManager:
    """Consumes adapter output streams. Writes to sub-agent transcripts (v5)."""

    def __init__(self, ws_manager, activity_translator, lifecycle_observer=None):
        self._ws = ws_manager
        self._activity_translator = activity_translator
        self._lifecycle = lifecycle_observer
        # Piece 3 Part A: provenance-based background-work classification.
        # Fed below from run_in_background tool_use chunks; read by
        # SubAgentManager status and the eviction gate. See
        # agent_os/daemon_v2/background_work.py for the classification rules.
        from agent_os.daemon_v2.background_work import BackgroundWorkRegistry
        self.background_work = BackgroundWorkRegistry()
        # Piece 3 Part E (keying fix): consumer slots are scoped by SESSION,
        # not just (project, handle) — two chat sessions running the same
        # sub-agent handle must not share/clobber each other's consumer task
        # or turn-open flag. Key: "{project_id}:{session_id}:{handle}".
        self._tasks: dict[str, asyncio.Task] = {}
        # same key -> True while a turn has produced activity
        # that no turn-closure has accounted for yet. A stream that ends with
        # an open turn died abnormally (→ on_error); a closed or never-opened
        # turn ending is a clean teardown (→ emit nothing). Closures: a
        # turn_complete chunk, or note_turn_closed() from the blocking-send
        # path (Pipe/ACP, which never emit turn_complete).
        self._turn_open: dict[str, bool] = {}
        # same key -> the SubAgentTranscript for the live consumer, so the
        # blocking-send turn-closer (note_turn_closed) can append the per-turn
        # boundary the consume() turn_complete branch appends for streaming
        # transports. Without it, blocking transports (Pipe/ACP/PTY) leave a
        # boundaryless transcript and the multi-turn split aliases.
        self._transcripts: dict[str, object] = {}
        # same key -> a FIFO queue of dispatch_ids enqueued but not yet
        # consumed by a boundary (TASK-dispatch-id-pairing). set_active_
        # dispatch() appends; the boundary write (consume()'s turn_complete
        # branch, or note_turn_closed for blocking transports) pops the
        # OLDEST entry, so the chat renderer can join a dispatch marker to
        # ITS OWN turn by id instead of by position.
        #
        # A per-key FIFO (not a single last-writer-wins slot) matters
        # because a second dispatch to the same handle can be enqueued
        # before the first turn's boundary has been written (rapid
        # re-dispatch — no busy-guard on the real dispatch path; the
        # transport cancels the prior turn and emits ITS boundary before the
        # next turn's query() runs). Boundaries therefore close in dispatch
        # order, so FIFO restores 1:1 pairing by construction — whichever id
        # was enqueued first is popped by whichever boundary closes first. A
        # single overwritable slot would let the second enqueue clobber the
        # first id before it's consumed, misattributing dispatch 2's id
        # onto dispatch 1's (possibly partial-text) aborted turn and losing
        # dispatch 2's own id entirely (Important review finding).
        self._active_dispatch_id: dict[str, "deque[str]"] = {}
        # Dispatch ids of hidden daemon turns (the pinned worker's memory
        # record turn, ``SubAgentManager.send(hidden=True)``): their chunks go
        # to the transcript as usual but are not broadcast live to the chat.
        # Dropped when the turn's boundary consumes the id.
        self._hidden_dispatches: set[str] = set()
        # Spec 241: same key -> {task id: the open run} of the agents that
        # worker started itself.
        self._own_runs: dict[str, dict[str, _OwnAgentRun]] = {}
        # Optional orchestration hooks. SubAgentManager wires these at
        # construction time; keeping them optional preserves standalone
        # ProcessManager use in tests and legacy embedders.
        self.on_turn_closed = None
        self.on_permission_request = None
        # ``(project_id, session_id, full tool arguments | None)`` on every
        # worker tool event (the transcript keeps a cut copy).
        self.on_worker_tool = None

    def set_turn_closed_callback(self, callback) -> None:
        self.on_turn_closed = callback

    def set_permission_request_callback(self, callback) -> None:
        self.on_permission_request = callback

    @staticmethod
    def _key(project_id: str, session_id: "str | None", handle: str) -> str:
        return f"{project_id}:{session_id or ''}:{handle}"

    @staticmethod
    def _append_turn_boundary(transcript, handle: str,
                              dispatch_id: "str | None" = None,
                              status: "str | None" = None) -> None:
        """Append the per-turn delimiter the read path splits on.

        Empty content → never renders (chatTransform gates empty agent rows;
        the unfiltered chat merge drops turn_complete rows outright).

        ``dispatch_id``, when given, is stamped onto the boundary row —
        ``read_sub_agent_summary`` surfaces it per-turn so the chat renderer
        can identity-join a dispatch marker to THIS turn (TASK-dispatch-id-
        pairing), rather than pairing markers to turns by position (which
        drifted once a transcript outlived the chat session that started
        it). Omitted (no key at all) when no active dispatch was recorded —
        e.g. legacy data, or a boundary that fires without a fresh dispatch.
        ``status``: how an own agent ended (spec 241); it has no terminal row
        in the session.
        """
        if transcript is not None:
            row = {
                "source": handle,
                "content": "",
                "timestamp": _now(),
                "chunk_type": "turn_complete",
            }
            if dispatch_id:
                row["dispatch_id"] = dispatch_id
            if status:
                row["status"] = status
            transcript.append(row)

    def set_active_dispatch(self, project_id: str, handle: str,
                            dispatch_id: "str | None",
                            *, session_id: "str | None" = None) -> None:
        """Enqueue the dispatch_id of the turn about to start on this handle.

        Called by ``SubAgentManager.send()`` right before it dispatches, so
        the boundary row this turn closes with can be stamped with the same
        id the message_routed marker carries in its ``_meta``
        (TASK-dispatch-id-pairing). APPENDS to a per-key FIFO rather than
        overwriting a single slot — see the ``_active_dispatch_id`` field
        comment for why a single slot is unsafe under rapid re-dispatch. A
        falsy ``dispatch_id`` is a no-op (nothing to enqueue); use
        ``clear_dispatch`` to remove a specific id that was enqueued but
        will never be consumed.
        """
        if not dispatch_id:
            return
        key = self._key(project_id, session_id, handle)
        self._active_dispatch_id.setdefault(key, deque()).append(dispatch_id)

    def mark_hidden_dispatch(self, dispatch_id: "str | None") -> None:
        """The turn ``dispatch_id`` starts is hidden: write its chunks to the
        transcript but broadcast none of them live (no worker bubble, no live
        capsule rows, no thinking). Its permission prompts still go out."""
        if dispatch_id:
            self._hidden_set().add(dispatch_id)

    def _hidden_set(self) -> set:
        return self.__dict__.setdefault("_hidden_dispatches", set())

    def clear_dispatch(self, project_id: str, handle: str, dispatch_id: str,
                       *, session_id: "str | None" = None) -> None:
        """Remove ONE specific, not-yet-consumed dispatch_id from this
        handle's queue.

        Guard against FIFO desync (Important review finding): if a dispatch
        fails after ``set_active_dispatch`` enqueued its id but BEFORE the
        transport ever owned the turn (``transport.dispatch()`` raised, or
        the blocking-send background task failed before producing a
        response), no boundary will EVER pop that id — left in the queue it
        would be handed to the NEXT dispatch's boundary instead of its own,
        permanently misaligning every later pairing on this handle. Removes
        by VALUE (not position), so an older still-pending id ahead of it
        in the queue is untouched. A no-op if the id isn't present (already
        consumed, or never enqueued).
        """
        key = self._key(project_id, session_id, handle)
        self._hidden_set().discard(dispatch_id)
        dq = self._active_dispatch_id.get(key)
        if dq is None:
            return
        try:
            dq.remove(dispatch_id)
        except ValueError:
            return
        if not dq:
            self._active_dispatch_id.pop(key, None)

    def _live_dispatch_ids(self, project_id: str, handle: str,
                           session_id: "str | None",
                           dispatch_id: "str | None") -> dict:
        """``{"dispatch_id", "initiator"}`` for a dispatched turn's live
        events, ``{}`` for a turn nobody dispatched (spec 195)."""
        if not dispatch_id:
            return {}
        ids = {"dispatch_id": dispatch_id}
        reader = getattr(self._lifecycle, "dispatch_initiator", None)
        if callable(reader):
            try:
                initiator = reader(project_id, handle, session_id)
            except Exception:  # noqa: BLE001 — a label must never stop the stream
                initiator = None
            if isinstance(initiator, str) and initiator:
                ids["initiator"] = initiator
        return ids

    def _current_dispatch(self, key: str) -> "str | None":
        """The dispatch_id of the turn in flight on ``key`` (the OLDEST queued
        id — the one the next boundary will pop), or None."""
        dq = self._active_dispatch_id.get(key)
        return dq[0] if dq else None

    def current_dispatch(self, project_id: str, handle: str,
                         *, session_id: "str | None" = None) -> "str | None":
        """The dispatch_id of the turn in flight on this handle, or None. A
        message steered into that turn is stamped with it (``steered_into``)
        so the chat can draw the worker's reply below the message."""
        return self._current_dispatch(self._key(project_id, session_id, handle))

    def _close_worker_display(self, project_id: str, handle: str,
                              session_id: "str | None") -> None:
        """Spec 100: flush a closing turn's pending live thinking."""
        closer = getattr(self._activity_translator, "on_worker_turn_closed", None)
        if closer is not None:
            closer(project_id, session_id=session_id, handle=handle)

    def _pop_active_dispatch(self, key: str) -> "str | None":
        """Pop and return the OLDEST enqueued dispatch_id for ``key``, or
        ``None`` if none is pending. Called at every boundary write so each
        closing turn consumes exactly the id that was enqueued for it, in
        FIFO order (TASK-dispatch-id-pairing)."""
        dq = self._active_dispatch_id.get(key)
        if not dq:
            return None
        dispatch_id = dq.popleft()
        if not dq:
            self._active_dispatch_id.pop(key, None)
        self._hidden_set().discard(dispatch_id)
        return dispatch_id

    def _matching_keys(self, project_id: str, handle: str) -> list[str]:
        """All consumer keys for (project, handle) across sessions — used by
        legacy session-less callers."""
        prefix = f"{project_id}:"
        suffix = f":{handle}"
        return [k for k in self._tasks
                if k.startswith(prefix) and k.endswith(suffix)]

    # ── One chunk: its transcript row, and what the chat hears ─────────

    @staticmethod
    def _chunk_row(handle: str, chunk) -> tuple[dict, "dict | None"]:
        """``(transcript row, display metadata)`` of one chunk."""
        entry = {
            "source": handle,
            "content": chunk.text,
            "timestamp": _now(),
            "chunk_type": chunk.chunk_type,
        }
        # Spec 100: additive fields (every reader branches on chunk_type and
        # ignores unknown keys). ``metadata`` is the display slice of a
        # tool/thinking chunk, so a reload shows what the live capsule showed;
        # ``dispatch_id`` (the caller's) ties an in-flight turn's rows to its
        # dispatch marker before the closing boundary exists.
        display = None
        if chunk.chunk_type in _WORKER_DISPLAY_CHUNKS:
            display = worker_display_meta(
                chunk.chunk_type, getattr(chunk, "metadata", None))
            if display:
                entry["metadata"] = display
        return entry, display

    def _show_chunk(self, project_id: str, session_id: "str | None", handle: str,
                    chunk, entry: dict, display: "dict | None", live_ids: dict,
                    plan: "dict | None" = None) -> None:
        """Broadcast one chunk live: a message as its bubble, a tool call, a
        result or thinking as capsule rows."""
        if chunk.chunk_type in ("response", "message") or chunk.chunk_type is None:
            self._ws.broadcast(project_id, {
                "type": "chat.sub_agent_message",
                "project_id": project_id,
                "session_id": session_id,
                "content": chunk.text,
                "source": handle,
                "timestamp": entry["timestamp"],
                **live_ids,
            })
        on_worker_chunk = getattr(
            self._activity_translator, "on_worker_chunk", None)
        if display is not None and on_worker_chunk is not None:
            # Spec 100: live capsule rows / thinking, in place of the
            # agent_output echo every frontend drops. Spec 222 §5.2: a plan
            # update rides along.
            on_worker_chunk(
                chunk.chunk_type, display, chunk.text, project_id,
                session_id=session_id, handle=handle, **live_ids,
                **({"plan": plan} if plan is not None else {}),
            )
        else:
            self._activity_translator.on_message(
                {"role": "agent", "source": handle, "content": chunk.text, "timestamp": entry["timestamp"]},
                project_id,
                session_id=session_id,
            )

    # ── Spec 241: the agents a worker starts itself ────────────────────

    async def _on_own_agent(self, project_id: str, session_id: "str | None",
                            handle: str, transcript, data: dict) -> bool:
        """One ``own_agent`` event. True when the work the cards show may
        have changed (a run opened or closed, or called a tool). It reads and
        writes this run only: nothing of the worker's turn."""
        key = self._key(project_id, session_id, handle)
        task_id = data["task_id"]
        if data["op"] == "started":
            if self._is_inside_a_card(project_id, session_id, handle):
                return False
            run = _OwnAgentRun(
                handle=f"{handle}:{task_id}",
                dispatch_id=f"{session_id}:{uuid4().hex[:8]}",
                initiator=f"worker:{handle}",
                transcript=SubAgentTranscript.open_for_handle(
                    transcript.workspace, f"{handle}:{task_id}"),
                calls={data["call_id"]})
            self._own_runs.setdefault(key, {})[task_id] = run
            run.transcript.append_brief(run.handle, data["prompt"], run.dispatch_id)
            await self._lifecycle.on_message_routed(
                project_id, run.handle, initiator=run.initiator,
                message_preview=data["description"],
                transcript_path=run.transcript.filepath,
                session_id=session_id, dispatch_id=run.dispatch_id,
                model=" · ".join(v for v in (data["agent_type"], data["model"]) if v),
                prompt=data["prompt"], kind=OWN_AGENT_KIND)
            return True
        run = self._own_runs.get(key, {}).get(task_id)
        if run is None:
            return False
        if data["op"] == "step":
            self._own_agent_step(project_id, session_id, run,
                                 transport_event_to_chunk(data["event"]))
            return data["event"].event_type == "tool_use"
        if data["error"]:
            self._own_agent_step(project_id, session_id, run, transport_event_to_chunk(
                TransportEvent(event_type="message", data={}, raw_text=data["error"])))
        self._close_own_run(project_id, session_id, key, task_id, data["status"])
        return True

    def _is_inside_a_card(self, project_id: str, session_id: "str | None",
                          handle: str) -> bool:
        """The worker's turn is itself a card (Orbital or another worker
        dispatched it) or a hidden daemon turn: its agents get no card."""
        initiator = self._lifecycle.dispatch_initiator(project_id, handle, session_id)
        return (initiator == "management_agent"
                or str(initiator).startswith("worker:")
                or self.current_dispatch(project_id, handle, session_id=session_id)
                in self._hidden_set())

    def _own_agent_step(self, project_id: str, session_id: "str | None",
                        run: _OwnAgentRun, chunk) -> None:
        if chunk.chunk_type == "tool_activity":
            run.calls.add(chunk.metadata["tool_id"])
        entry, display = self._chunk_row(run.handle, chunk)
        entry["dispatch_id"] = run.dispatch_id
        run.transcript.append(entry)
        self._show_chunk(project_id, session_id, run.handle, chunk, entry, display,
                         {"dispatch_id": run.dispatch_id, "initiator": run.initiator})

    def _close_own_run(self, project_id: str, session_id: "str | None",
                       key: str, task_id: str, status: str) -> None:
        run = self._own_runs[key].pop(task_id)
        self._append_turn_boundary(
            run.transcript, run.handle, run.dispatch_id, status=status)
        self._close_worker_display(project_id, run.handle, session_id)
        self._ws.broadcast(project_id, {
            "type": f"sub_agent.{status}",
            "project_id": project_id,
            "session_id": session_id,
            "handle": run.handle,
        })

    def own_agents_running(self) -> set[str]:
        """The dispatch ids of every open own-agent run."""
        return {run.dispatch_id for runs in self._own_runs.values()
                for run in runs.values()}

    def own_agent_calls(self, project_id: str, session_id: "str | None",
                        handle: str) -> set[str]:
        """The tool calls whose work a running own agent's card shows."""
        runs = self._own_runs.get(self._key(project_id, session_id, handle), {})
        return {call for run in runs.values() for call in run.calls}

    async def start(self, project_id: str, handle: str, adapter, transcript=None,
                    *, session_id: str | None = None) -> None:
        """Start background task consuming adapter.read_stream().

        ``session_id`` is the management session that owns this sub-agent. It is
        forwarded to every lifecycle event the consumer fires so the push lands
        under the correct SessionKey. Without it, ``on_completed`` /
        ``on_error`` would default to the single-loop sentinel and silently
        drop on non-default sessions (see investigation
        ``INVESTIGATION-2026-05-28-backend-still-broken.md`` — this is the SDK
        transport completion path the prior fix missed).
        """
        key = self._key(project_id, session_id, handle)
        # Piece 3 Part E: never silently overwrite a still-live consumer's
        # slot (the respawn-over-leak clobber). Cancel-and-await the old one
        # so exactly one consumer owns the key.
        prior = self._tasks.get(key)
        if prior is not None and not prior.done():
            logger.warning(
                "ProcessManager.start: live consumer already registered for "
                "%s — cancelling it before starting a new one", key,
            )
            prior.cancel()
            try:
                await prior
            except (asyncio.CancelledError, Exception):
                pass
            # TASK-dispatch-id-pairing, guard (b): a respawn discards the OLD
            # transport/adapter entirely — any dispatch_id(s) still queued
            # for it will never be popped by a real boundary (that turn's
            # consumer is gone). Fail closed: clear them here rather than
            # risk a stale id leaking into the NEW incarnation's pairing.
            self._active_dispatch_id.pop(key, None)

        async def consume():
            last_response_text = ""
            last_error_text = ""
            # Spec 193: what the error chunk says about itself (a refusal's
            # ``reason`` and the agent's ``name``), handed to on_error so the
            # durable row can carry it for the UI's own sentence.
            last_error_detail: dict = {}
            try:
                async for chunk in adapter.read_stream():
                    if chunk.chunk_type == "turn_complete":
                        # Route by the transport's honest cause. Only a
                        # verified success may be reported as completed
                        # (TASK-honest-subagent-completion-reporting):
                        #   success → on_completed
                        #   stopped → deliberate teardown, emit nothing
                        #   error / missing → on_error
                        meta = getattr(chunk, "metadata", None) or {}
                        cause = meta.get("cause")
                        # Spec 129: ``origin="self"`` is a turn the CLI ran
                        # on its own (a run_in_background shell exited and
                        # it enqueued its own task notification). Nothing
                        # dispatched it, so it pops no dispatch id (that
                        # would desync the FIFO), fires neither on_completed
                        # nor on_error, and is recorded as the worker
                        # CONTINUING. Resume identity, the transcript
                        # boundary and the turn-closed hook still apply.
                        # Transports that do not stamp origin (codex, ACP,
                        # Pi) read as dispatch boundaries, unchanged.
                        self_turn = meta.get("origin") == "self"
                        _count_subagent_turn(
                            handle, cause, self_turn, meta.get("usage"))
                        # A transport's notes about the worker's environment
                        # (a sandbox the user must fix in the CLI's own
                        # config) travel on the turn's result, whatever its
                        # cause, so the manager relays them to the user.
                        take_notes = getattr(
                            getattr(adapter, "_transport", None),
                            "take_notes", None)
                        raw_notes = take_notes() if callable(take_notes) else None
                        notes = ([n for n in raw_notes if isinstance(n, str) and n.strip()]
                                 if isinstance(raw_notes, list) else [])
                        if notes:
                            note_text = "\n\n".join(notes)
                            last_response_text = (
                                f"{last_response_text}\n\n{note_text}"
                                if last_response_text else note_text)
                            last_error_text = (
                                f"{last_error_text}\n\n{note_text}"
                                if last_error_text else note_text)
                        # Resume persistence: a completed turn (success OR
                        # error — a failed turn still has a live, resumable
                        # session) carries the thread's resume identity.
                        # Record it before the lifecycle event so the id is
                        # on disk even if injection fails. cause=stopped is
                        # skipped: the id was recorded at the last completed
                        # turn (TASK-resume-persistence).
                        # interrupted: the turn was cancelled but the thread
                        # is alive and resumable.
                        if (self._lifecycle and meta.get("session_id")
                                and cause in ("success", "error", "interrupted")):
                            # Piece 3 Part F: persist the process identity
                            # (pid + create_time) alongside the resume
                            # record, so a later spawn can detect a
                            # still-live attachment and never double-attach.
                            proc = getattr(
                                getattr(adapter, "_transport", None),
                                "_proc", None)
                            try:
                                proc_pid = proc.pid
                                proc_create_time = proc.create_time()
                            except Exception:
                                proc_pid, proc_create_time = None, None
                            await self._lifecycle.on_thread_update(
                                project_id, handle,
                                claude_session_id=meta["session_id"],
                                model=meta.get("model"),
                                session_id=session_id,
                                proc_pid=proc_pid,
                                proc_create_time=proc_create_time,
                                rollout_path=meta.get("rollout_path"),
                            )
                        if self._lifecycle and transcript is not None:
                            if self_turn:
                                await self._lifecycle.on_continued(
                                    project_id, handle,
                                    summary=last_response_text or last_error_text or "",
                                    transcript_path=transcript.filepath,
                                    session_id=session_id,
                                    cause=cause or "success",
                                )
                            elif cause == "success":
                                await self._lifecycle.on_completed(
                                    project_id, handle,
                                    summary=last_response_text or "(no output)",
                                    transcript_path=transcript.filepath,
                                    session_id=session_id,
                                )
                            elif cause == "stopped":
                                pass  # clean reap — a kill is not a completion
                            elif cause == "interrupted":
                                # Turn cancelled while the agent lives on
                                # (Codex cancel decision; no teardown event
                                # will speak). An awaiting management session
                                # must be woken honestly — silence here is
                                # the Part-C hang class.
                                await self._lifecycle.on_turn_interrupted(
                                    project_id, handle,
                                    transcript_path=transcript.filepath,
                                    session_id=session_id,
                                )
                            else:
                                await self._lifecycle.on_error(
                                    project_id, handle,
                                    last_error_text
                                    or "turn ended without a completion signal",
                                    transcript.filepath,
                                    session_id=session_id,
                                    **({"detail": last_error_detail}
                                       if last_error_detail else {}),
                                )
                        # Append a turn boundary so read_sub_agent_summary can
                        # split the transcript per-turn (multi-turn display).
                        # Appended for EVERY terminal cause — including "stopped"
                        # (an SDK per-turn cancel fired when a new dispatch
                        # arrives mid-stream): the stopped turn still has a
                        # preceding message_routed marker, so omitting its
                        # boundary would drift the i-th marker ↔ i-th slice
                        # pairing and alias the next turn's text into this
                        # dispatch's bubble (TASK-subagent-last-message-display).
                        # Consume (pop) the OLDEST queued dispatch_id so it
                        # stamps ONLY this boundary, in FIFO order — a later
                        # turn with no fresh send() call must never inherit
                        # a stale id (TASK-dispatch-id-pairing).
                        self._close_worker_display(project_id, handle, session_id)
                        self._append_turn_boundary(
                            transcript, handle,
                            None if self_turn else self._pop_active_dispatch(key))
                        # A vendor refusal (the error's reason) and its words,
                        # for the setup engine's status record — taken before
                        # the per-turn state resets. Passed only when present.
                        refusal = ({"reason": last_error_detail["reason"],
                                    "text": last_error_text}
                                   if cause == "error" and last_error_detail.get("reason")
                                   else None)
                        last_response_text = ""  # reset for next turn
                        last_error_text = ""
                        last_error_detail = {}
                        self._turn_open[key] = False
                        if self.on_turn_closed is not None:
                            await self.on_turn_closed(
                                project_id, handle, session_id=session_id,
                                cause="continued" if self_turn else cause,
                                **({"refusal": refusal} if refusal else {}),
                            )
                        continue
                    if chunk.chunk_type == "thread_started":
                        # BACKLOG 005 §4a — eager resume-record persistence.
                        # The transport surfaced the upstream session id at
                        # turn START (SDK init message). Persist it NOW, before
                        # the turn completes, so a concurrent @-mention/dispatch
                        # in the same chat session re-attaches at the provider
                        # level instead of starting cold. The terminal
                        # turn_complete still re-records (refreshing model/pid),
                        # so this is purely additive. A control event — never
                        # written to the transcript, never broadcast.
                        meta = getattr(chunk, "metadata", None) or {}
                        sid = meta.get("session_id")
                        if self._lifecycle and sid:
                            proc = getattr(
                                getattr(adapter, "_transport", None),
                                "_proc", None)
                            try:
                                proc_pid = proc.pid
                                proc_create_time = proc.create_time()
                            except Exception:
                                proc_pid, proc_create_time = None, None
                            await self._lifecycle.on_thread_update(
                                project_id, handle,
                                claude_session_id=sid,
                                model=meta.get("model"),
                                session_id=session_id,
                                proc_pid=proc_pid,
                                proc_create_time=proc_create_time,
                                rollout_path=meta.get("rollout_path"),
                            )
                        continue
                    if chunk.chunk_type == "own_agent":
                        # Spec 241: an agent the worker started itself. Out of
                        # here before anything of the worker's own turn (its
                        # reply, its dispatch, its transcript) is reached.
                        if (transcript is not None and self._lifecycle is not None
                                and await self._on_own_agent(
                                    project_id, session_id, handle, transcript,
                                    chunk.metadata)):
                            listener = getattr(adapter, "_on_status_change", None)
                            if callable(listener):
                                listener()
                        continue
                    if chunk.chunk_type == "interaction_required":
                        # A reverse request blocks the current provider turn;
                        # it is control-plane state, not transcript content.
                        # Wake the owning management session so it can answer
                        # through agent_message(respond) on the same request.
                        self._turn_open[key] = True
                        metadata = getattr(chunk, "metadata", None) or {}
                        if self._lifecycle is not None:
                            await self._lifecycle.on_interaction_required(
                                project_id, handle,
                                interaction_id=str(
                                    metadata.get("interaction_id", "")),
                                kind=str(metadata.get("kind", "question")),
                                prompt=str(
                                    metadata.get("prompt")
                                    or metadata.get("question") or ""),
                                options=metadata.get("options"),
                                plan=metadata.get("plan"),
                                session_id=session_id,
                                form=metadata.get("form"),
                            )
                        # Spec 195: a question the user answers is a wait on
                        # the user, like a permission card; the adapter's own
                        # status listener pushes it (and the answer clears it).
                        listener = getattr(adapter, "_on_status_change", None)
                        if callable(listener):
                            listener()
                        continue
                    entry, display = self._chunk_row(handle, chunk)
                    current_dispatch = self._current_dispatch(key)
                    # Spec 129: a queued id belongs to the NEXT dispatch
                    # (set_active_dispatch precedes the recap build that
                    # precedes the query). While the transport reports no
                    # dispatch pending, the rows are a self-initiated
                    # turn's and must not borrow that id. Transports without
                    # the flag (codex, ACP, Pi) stamp as before.
                    pending = getattr(
                        getattr(adapter, "_transport", None),
                        "dispatch_pending", None)
                    if current_dispatch and pending is not False:
                        entry["dispatch_id"] = current_dispatch
                    # Spec 195: the live events below carry the dispatch this
                    # chunk belongs to and who started it, so the chat can put
                    # it in that dispatch's card the moment it arrives (before
                    # the marker row exists). None on a self-initiated turn.
                    live_ids = self._live_dispatch_ids(
                        project_id, handle, session_id, entry.get("dispatch_id"))
                    # A hidden daemon turn (the memory record turn): kept in
                    # the transcript, never drawn live in the chat.
                    hidden_turn = (entry.get("dispatch_id") is not None
                                   and entry.get("dispatch_id") in self._hidden_set())
                    # Write to sub-agent transcript (v5: never to management session)
                    if transcript is not None:
                        transcript.append(entry)

                    if (chunk.chunk_type in ("tool_activity", "tool_result")
                            and self.on_worker_tool is not None):
                        self.on_worker_tool(
                            project_id, session_id,
                            (getattr(chunk, "metadata", None) or {}).get("tool_input"))

                    # Any non-closure chunk means a turn is in flight; a
                    # stream that ends while one is open died abnormally.
                    self._turn_open[key] = True
                    # Spec 129: a self-initiated turn has no dispatch to
                    # clear the adapter's idle flag (dispatch does it for a
                    # dispatched turn; the adapter sets it back at the
                    # boundary), and the status endpoint reads is_idle().
                    # Its first chunk is what makes it ``running``.
                    if getattr(adapter, "_idle", None) is True:
                        adapter._idle = False

                    # Piece 3 Part A — provenance capture: a shell tool_use
                    # (Bash, or PowerShell on Windows) with
                    # run_in_background=true IS the registration of real
                    # background work (the only trusted classifier; see
                    # background_work.py). tool_input survives into
                    # chunk.metadata via transport_event_to_chunk
                    # (transports/base.py).
                    if chunk.chunk_type == "tool_activity":
                        meta = getattr(chunk, "metadata", None) or {}
                        tool_input = meta.get("tool_input") or {}
                        if (meta.get("tool_name") in ("Bash", "PowerShell")
                                and tool_input.get("run_in_background")):
                            root_proc = getattr(
                                getattr(adapter, "_transport", None),
                                "_proc", None,
                            )
                            self.background_work.register(
                                project_id, session_id or "", handle,
                                command=str(tool_input.get("command", "")),
                                root_proc=root_proc,
                                tool_use_id=meta.get("tool_id"),
                            )

                    if chunk.chunk_type == "error":
                        # Keep error text out of last_response_text — it is
                        # not a "summary"; it feeds on_error at turn close.
                        last_error_text = chunk.text
                        err_meta = getattr(chunk, "metadata", None) or {}
                        last_error_detail = {
                            k: err_meta[k] for k in ("reason", "name")
                            if isinstance(err_meta.get(k), str) and err_meta[k]
                        }

                    # Track last response text for completion summary
                    if chunk.chunk_type in ("response", "message") or chunk.chunk_type is None:
                        last_response_text = chunk.text

                    if chunk.chunk_type == "approval_request":
                        metadata = getattr(chunk, 'metadata', {}) or {}
                        request_id = str(
                            metadata.get("request_id")
                            or metadata.get("permission_id") or "")
                        handled = False
                        if self.on_permission_request is not None and request_id:
                            handled = await self.on_permission_request(
                                project_id, handle, request_id,
                                session_id=session_id, metadata=metadata,
                            )
                        if not handled:
                            raw_tool_args = metadata.get(
                                "tool_input", metadata.get("tool_args", {}))
                            tool_args = (
                                dict(raw_tool_args)
                                if isinstance(raw_tool_args, dict)
                                else {"input": raw_tool_args}
                            )
                            if metadata.get("options"):
                                tool_args["permission_options"] = metadata["options"]
                            self._ws.broadcast(project_id, {
                            "type": "approval.request",
                            "project_id": project_id,
                            "session_id": session_id,
                            "what": f"Sub-agent {handle} requests approval",
                            "tool_name": metadata.get("tool_name", ""),
                            "tool_call_id": request_id,
                            "tool_args": tool_args,
                            "source": handle,
                            "recent_activity": [],
                            })

                    if not hidden_turn:  # nothing of one is drawn live
                        self._show_chunk(
                            project_id, session_id, handle, chunk, entry, display,
                            live_ids, plan_of_chunk(
                                chunk.chunk_type, getattr(chunk, "metadata", None)))

                # Stream ended. With an open turn this is an abnormal death
                # (process died without any completion signal — path c); a
                # closed or never-opened turn is a clean teardown and must
                # emit NOTHING. The old unconditional on_completed here is
                # what stamped "completed" on killed sub-agents.
                self._close_worker_display(project_id, handle, session_id)
                if self._turn_open.get(key):
                    # FIFO desync guard, closure requested after re-review
                    # (TASK-dispatch-id-pairing): no turn_complete was ever
                    # emitted for this turn, so no boundary will EVER pop
                    # its queued id. Discard it (no boundary row is written
                    # here either, unchanged) — left queued it would leak
                    # into whatever dispatch runs next on this key.
                    self._pop_active_dispatch(key)
                    if self.on_turn_closed is not None:
                        await self.on_turn_closed(
                            project_id, handle, session_id=session_id,
                            cause="stream_ended",
                        )
                    if self._lifecycle and transcript is not None:
                        await self._lifecycle.on_error(
                            project_id, handle,
                            last_error_text
                            or "stream ended without a completion signal",
                            transcript.filepath,
                            session_id=session_id,
                        )
            except asyncio.CancelledError:
                pass
            except Exception as e:
                # Same FIFO guard: an unexpected exception inside the
                # consumer loop itself means this turn's boundary will
                # never be written either — discard its queued id.
                self._pop_active_dispatch(key)
                if self.on_turn_closed is not None:
                    await self.on_turn_closed(
                        project_id, handle, session_id=session_id,
                        cause="consumer_exception",
                    )
                if self._lifecycle and transcript is not None:
                    await self._lifecycle.on_error(
                        project_id, handle, str(e), transcript.filepath,
                        session_id=session_id,
                    )
            finally:
                # Spec 241: whatever ended the worker ended its own agents.
                for task_id in list(self._own_runs.get(key, ())):
                    self._close_own_run(project_id, session_id, key, task_id, "stopped")

        task = asyncio.create_task(consume())
        self._tasks[key] = task
        self._transcripts[key] = transcript

    def note_turn_closed(self, project_id: str, handle: str,
                         session_id: "str | None" = None) -> None:
        """Mark the current turn as accounted for by a lifecycle event.

        Called by the blocking-send path (Pipe/ACP — transports that never
        emit ``turn_complete``) after it fires on_completed/on_error itself,
        so a later clean teardown's stream-end is not misread as an abnormal
        mid-turn death.

        This is the blocking-transport analog of the consume() turn_complete
        branch, so it also appends the per-turn boundary, popping the OLDEST
        queued dispatch_id (TASK-dispatch-id-pairing, FIFO): without a
        boundary a blocking transcript has ZERO of them and the multi-turn
        split collapses to one slice, aliasing the last turn's text onto the
        first dispatch.

        (Minor review finding, resolved: this used to special-case
        ``session_id=None`` as "clear the turn_open flag in every matching
        (project, handle) slot, no boundary" — a legacy fallback from before
        per-session keying (Piece 3 Part E). Confirmed dead: every real
        caller (``SubAgentManager._dispatch_async``'s blocking-send path)
        always passes a concrete ``session_id``, and the fallback's
        "clear every session's flag but write no boundary, pop no id"
        behavior doesn't even have a well-defined dispatch_id/transcript to
        act on when scanning multiple sessions at once. Removed rather than
        patched to "honor the invariant": ``session_id`` (including a bare
        ``None``) now always resolves to its own single key via ``_key()``,
        the same as every other call — one code path, no silent partial
        cleanup.)
        """
        key = self._key(project_id, session_id, handle)
        self._turn_open[key] = False
        self._close_worker_display(project_id, handle, session_id)
        self._append_turn_boundary(
            self._transcripts.get(key), handle,
            self._pop_active_dispatch(key))

    async def stop(self, project_id: str, handle: str, *,
                   session_id: "str | None" = None) -> None:
        """Cancel consumer task(s). Exact session slot when ``session_id`` is
        given; all of (project, handle)'s slots otherwise (legacy callers)."""
        if session_id is not None:
            keys = [self._key(project_id, session_id, handle)]
        else:
            keys = self._matching_keys(project_id, handle)
        for key in keys:
            self._turn_open.pop(key, None)
            self._transcripts.pop(key, None)
            self._active_dispatch_id.pop(key, None)
            task = self._tasks.pop(key, None)
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
