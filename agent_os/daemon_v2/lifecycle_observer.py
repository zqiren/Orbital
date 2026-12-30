# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lifecycle observer — injects system messages on sub-agent state transitions.

Every sub-agent lifecycle event (start, message route, completion, error)
injects a system message into the management agent's session with [Sub-agent]
prefix and transcript path.
"""

import logging
import json
from datetime import datetime, timezone

from agent_os import telemetry
from agent_os.telemetry.diagnostics import classify_stderr

logger = logging.getLogger(__name__)

# Spec 161: ``initiator`` prefix of a dispatch the top-of-session worker made
# (mirrors dispatch_tools.WORKER_INITIATOR_PREFIX).
_WORKER_PREFIX = "worker:"


def _limit_clause(resets_at: str | None) -> str:
    """Spec 197: the one normalised clause the manager reads on a worker's
    usage-limit row (the row lands at the conversation tail, so nothing
    cached changes). The time is this machine's local clock."""
    if resets_at:
        try:
            at = datetime.fromisoformat(resets_at.replace("Z", "+00:00")).astimezone()
        except ValueError:
            at = None
        if at is not None:
            return (f"Usage limit reached; back at {at:%H:%M} local time "
                    f"({at:%Y-%m-%d}).")
    return "Usage limit reached; reset time unknown."


def _did_not_finish(child: str, reason: str) -> str:
    """What the dispatching worker reads when its child ended without a result."""
    return (f"Your dispatched worker {child} did not finish: {reason}. "
            "Decide what to do next.")


class LifecycleObserver:
    """Observes sub-agent state transitions and injects trace messages
    into the management agent's session."""

    def __init__(self, agent_manager, ws_manager):
        self._agent_manager = agent_manager
        self._ws = ws_manager
        # Spec 212: ``(project_id, session_id, handle) -> quota key`` of the
        # account the worker runs on (None = the bare slug, as before).
        self.quota_key_of = None
        # Fanout join core (spec 009, Task 2/6): None until app startup wires
        # it post-construction (mirrors SubAgentManager._fanout_registry).
        # When set, every terminal-event method below routes the event
        # through it FIRST — a fanout-member handle's per-worker session
        # injection is absorbed into the group's single join summary instead
        # of firing individually.
        self.fanout_registry = None
        # Pinned-dispatch registry (spec 074). SubAgentManager pushes the
        # initiator of each dispatch here (``set_dispatch_initiator``) at
        # dispatch time; the terminal-event methods below read it to decide
        # whether to stamp the OPT-IN ``suppress_wake`` flag on their meta.
        # Kept HERE (push model) rather than resolved through a wired-in
        # callback because ``_lifecycle_observer`` is attached to
        # SubAgentManager post-construction — a pull would depend on wiring
        # order. A key stays pinned until a later non-pinned dispatch for the
        # same (project, session, handle) overwrites it, so straggler
        # terminals of a pinned exchange (stop, queue-drop) stay suppressed.
        # Unknown keys read as NOT pinned — fail-open to today's wake.
        self._pinned_dispatches: set[tuple[str, str | None, str]] = set()
        # Quiescence hook (spec 074): ``(project_id, session_id) -> None``,
        # wired by agents_v2.configure to the pinned-consolidation
        # coordinator. Fired on every SUPPRESSED (pinned) terminal event so
        # the 10-minute quiet-period timer starts/resets. None → no-op.
        self.pinned_terminal_hook = None
        # Queue-dispatch registry, the same push model as the pinned set above:
        # a queue item the user assigned to a worker is dispatched with
        # ``initiator="queue_item"``. Its terminal event is the item's own
        # outcome, so the dispatcher gets first refusal on it via
        # ``queue_terminal_hook`` before the management agent is woken.
        self._queue_dispatches: set[tuple[str, str | None, str]] = set()
        # ``(project_id, session_id, handle, kind, summary, transcript_path)
        # -> bool``, wired by agents_v2.configure to the queue dispatcher.
        # True means the dispatcher settled its item from this event and no
        # verdict turn is needed — the row still lands, the manager never
        # wakes, exactly like a pinned dispatch. False falls through to
        # today's wake (no matching item, or the item asked to be reviewed).
        self.queue_terminal_hook = None
        # Spec 161: a dispatch made by the worker at the top of the session
        # (``initiator="worker:<parent>"``) — child key -> parent handle. The
        # child's marker and terminals then stamp ``suppress_wake`` (the
        # Orbital loop is not the one waiting) and each terminal is handed to
        # ``worker_terminal_hook`` so the parent hears it as its next turn.
        # Like the pinned set, an entry is only replaced by a later dispatch
        # to the same child, so a straggler terminal still reaches the parent.
        self._worker_dispatches: dict[tuple[str, str | None, str], str] = {}
        # ``(project_id, session_id, parent, *, child, kind, content) -> None``,
        # wired at app assembly to ``AgentManager._deliver_worker_result``.
        self.worker_terminal_hook = None
        # Spec 195: every key that ever had a dispatch, so
        # ``dispatch_initiator`` can tell "the manager dispatched it" from
        # "never seen". Bounded by (session, agent) pairs, like the sets above.
        self._dispatched_keys: set[tuple[str, str | None, str]] = set()
        # Spec 195: questions the USER answers (a pinned or worker-dispatched
        # turn asked them): interaction id -> {"key": (project, session,
        # handle), "card": the approval.request payload}. Read by
        # SubAgentManager's approval lookups; an entry goes when answered, or
        # when a lookup finds the transport no longer waits on it.
        self._user_questions: dict[str, dict] = {}

    def set_dispatch_initiator(self, project_id: str, handle: str,
                               initiator: str, *,
                               session_id: str | None = None,
                               hidden: bool = False) -> None:
        """Record who initiated the CURRENT dispatch for this handle.

        ``hidden`` marks a daemon turn the user never sees (the pinned
        worker's memory record turn): its end is not the end of the user's
        turn, so the phone does not hear it (``_phone_hears``).

        ``initiator == "user_pinned"`` marks the key pinned, ``"queue_item"``
        marks it a queue dispatch; anything else clears both. Called by
        ``SubAgentManager._dispatch_prompt_locked`` for every dispatch
        (immediate and queue-drained), so the registry always reflects the
        latest turn's initiator when its terminal event fires.
        """
        key = (project_id, session_id, handle)
        self._dispatched_keys.add(key)
        hidden_keys = self.__dict__.setdefault("_hidden_dispatches", set())
        if hidden:
            hidden_keys.add(key)
        else:
            hidden_keys.discard(key)
        if initiator == "user_pinned":
            self._pinned_dispatches.add(key)
        else:
            self._pinned_dispatches.discard(key)
        if initiator == "queue_item":
            self._queue_dispatches.add(key)
        else:
            self._queue_dispatches.discard(key)
        if isinstance(initiator, str) and initiator.startswith(_WORKER_PREFIX):
            self._worker_dispatches[key] = initiator[len(_WORKER_PREFIX):]
        else:
            self._worker_dispatches.pop(key, None)

    def parent_of(self, project_id: str, handle: str,
                  session_id: str | None) -> str | None:
        """The worker that dispatched this handle's current turn (spec 161)."""
        return self._worker_dispatches.get((project_id, session_id, handle))

    def children_of(self, project_id: str, session_id: str | None,
                    parent: str) -> list[str]:
        """Handles whose latest dispatch came from ``parent`` (spec 161)."""
        return [h for (pid, sid, h), p in self._worker_dispatches.items()
                if pid == project_id and sid == session_id and p == parent]

    def initiator_of(self, project_id: str, handle: str,
                     session_id: str | None) -> str:
        """This handle's own last initiator, as far as the registries know:
        the one a daemon follow-up turn to it should carry (spec 161)."""
        key = (project_id, session_id, handle)
        if key in self._queue_dispatches:
            return "queue_item"
        if key in self._pinned_dispatches:
            return "user_pinned"
        return "management_agent"

    def dispatch_initiator(self, project_id: str, handle: str,
                           session_id: str | None) -> str | None:
        """The initiator of this handle's CURRENT dispatch, exactly as it was
        dispatched (``worker:<parent>`` included), or None when the registries
        have never seen the key. Spec 195: stamped on the worker's live
        events so the chat can route them to the dispatch's card before the
        marker row exists."""
        key = (project_id, session_id, handle)
        if key in self._worker_dispatches:
            return f"{_WORKER_PREFIX}{self._worker_dispatches[key]}"
        if key in self._queue_dispatches:
            return "queue_item"
        if key in self._pinned_dispatches:
            return "user_pinned"
        if key in self._dispatched_keys:
            return "management_agent"
        return None

    def user_question(self, interaction_id: str) -> dict | None:
        """``{"key", "card"}`` for a question the user answers, else None."""
        return self._user_questions.get(interaction_id)

    def user_questions(self) -> list[tuple[str, dict]]:
        return list(self._user_questions.items())

    def forget_user_question(self, interaction_id: str) -> None:
        self._user_questions.pop(interaction_id, None)

    def _parent_for(self, project_id: str, handle: str, session_id: str | None,
                    initiator: str | None = None) -> str | None:
        if initiator is not None:
            if initiator.startswith(_WORKER_PREFIX):
                return initiator[len(_WORKER_PREFIX):]
            return None
        return self.parent_of(project_id, handle, session_id)

    def _fire_worker_terminal_hook(self, project_id: str, session_id: str | None,
                                   parent: str, *, child: str, kind: str,
                                   content: str) -> None:
        """Hand a child's terminal to the worker that dispatched it. Never raises."""
        if self.worker_terminal_hook is None:
            return
        try:
            self.worker_terminal_hook(project_id, session_id, parent,
                                      child=child, kind=kind, content=content)
        except Exception:
            logger.exception(
                "worker_terminal_hook raised for %s/%s (%s -> %s)",
                project_id, session_id, child, parent,
            )

    def _quota_key(self, project_id: str, session_id: str | None,
                   handle: str) -> str | None:
        """The quota key of the account ``handle`` ran on; None = its slug."""
        resolver = getattr(self, "quota_key_of", None)
        if not callable(resolver):
            return None
        try:
            key = resolver(project_id, session_id, handle)
        except Exception:  # noqa: BLE001 — the bare slug, as before
            return None
        return key if isinstance(key, str) and key else None

    def _is_pinned_dispatch(self, project_id: str, handle: str,
                            session_id: str | None) -> bool:
        return (project_id, session_id, handle) in self._pinned_dispatches

    def _phone_hears(self, project_id: str, handle: str,
                     session_id: str | None) -> bool:
        """This terminal ends the user's own pinned turn: the broadcast is
        stamped ``pinned`` and the phone buzzes (``phone_push.choice``). A
        hidden daemon turn on a pinned worker (the memory record turn, whose
        reply is "Recorded.") is not one."""
        key = (project_id, session_id, handle)
        return (key in self._pinned_dispatches
                and key not in self.__dict__.get("_hidden_dispatches", ()))

    def _fire_pinned_terminal_hook(self, project_id: str,
                                   session_id: str | None) -> None:
        """Kick the quiescence timer for a pinned terminal event. Never raises."""
        if self.pinned_terminal_hook is None:
            return
        try:
            self.pinned_terminal_hook(project_id, session_id)
        except Exception:
            logger.exception(
                "pinned_terminal_hook raised for %s/%s", project_id, session_id,
            )

    def _settle_queue_item(self, project_id: str, handle: str,
                           session_id: str | None, *, kind: str,
                           summary: str, transcript_path: str) -> bool:
        """Offer a queue dispatch's terminal event to the queue dispatcher.

        True when the dispatcher closed its item on this event — the caller
        then suppresses the wake, because the verdict turn it would buy has
        already happened: the worker the user picked finished, and what it
        finished with IS the outcome. Never raises: a hook failure falls back
        to waking the manager, which is what happened before this existed.
        """
        if self.queue_terminal_hook is None:
            return False
        if (project_id, session_id, handle) not in self._queue_dispatches:
            return False
        if self._has_running_children(project_id, session_id, handle):
            # Spec 161 §5.9: this turn only handed the job on. The item
            # settles on the follow-up turn the child's result triggers
            # (delivered as ``queue_item``); meanwhile no verdict turn either.
            return True
        try:
            return bool(self.queue_terminal_hook(
                project_id, session_id, handle,
                kind=kind, summary=summary, transcript_path=transcript_path,
            ))
        except Exception:
            logger.exception(
                "queue_terminal_hook raised for %s/%s (%s)",
                project_id, session_id, handle,
            )
            return False

    def _has_running_children(self, project_id: str, session_id: str | None,
                              handle: str) -> bool:
        check = getattr(self._agent_manager, "has_running_children", None)
        if not callable(check):
            return False
        try:
            return bool(check(project_id, session_id, handle))
        except Exception:
            logger.exception("has_running_children raised for %s/%s (%s)",
                             project_id, session_id, handle)
            return False

    def _absorb_terminal(self, project_id: str, handle: str,
                         session_id: str | None, *, kind: str,
                         summary: str, transcript_path: str) -> bool:
        """Route a terminal event through ``fanout_registry`` if wired.
        Returns True when the caller must skip its own ``_inject`` (the WS
        broadcast still fires unconditionally — the progress card needs it
        regardless of fanout membership)."""
        if self.fanout_registry is None:
            return False
        try:
            return self.fanout_registry.absorb_terminal(
                project_id, handle, session_id, kind=kind, summary=summary,
                transcript_path=transcript_path,
            )
        except Exception:
            logger.exception(
                "fanout_registry.absorb_terminal raised for %s/%s "
                "(kind=%s) — falling back to per-worker injection",
                project_id, handle, kind,
            )
            return False

    async def on_started(self, project_id: str, handle: str, initiator: str,
                         transcript_path: str = "unknown",
                         *, session_id: str | None = None,
                         inject: bool = True) -> None:
        """Sub-agent process spawned.

        ``inject=False`` suppresses the session injection (the WS broadcast
        always fires — frontend status chips need it). Used by spawn-on-demand
        ``send`` (TASK-collapse-dispatch-to-send H2): one action, one session
        message — the dispatch ack carries the spawn/resume status, so a
        standalone "started" line would double-announce.
        """
        if inject:
            content = f"[Sub-agent] {handle} started (initiated by: {initiator}). Transcript: {transcript_path}"
            await self._inject(project_id, content, session_id=session_id)
        self._ws.broadcast(project_id, {
            "type": "sub_agent.started",
            "project_id": project_id,
            "handle": handle,
            "initiator": initiator,
            "session_id": session_id,
        })

    async def on_message_routed(self, project_id: str, handle: str, initiator: str,
                                message_preview: str, transcript_path: str,
                                *, session_id: str | None = None,
                                dispatch_id: str | None = None,
                                model: str | None = None,
                                prompt: str | None = None,
                                kind: str | None = None) -> None:
        """A message was routed to a sub-agent.

        ``prompt`` (spec 241): the whole brief, on the live event only. It is
        stored once, as the opening row of the agent's transcript, and
        ``/chat`` reads it from there. ``kind`` tags the marker's ``_kind``.

        ``model`` (batch 1214): the model an Orbital worker runs on, which
        its card shows; stamped on the marker's ``_meta`` and the
        ``sub_agent.dispatched`` event. Omitted for every CLI agent.

        ``dispatch_id`` (TASK-dispatch-id-pairing), when given, is stamped
        onto this marker's ``_meta`` alongside ``handle``/``transcript_path``
        — the identity the chat renderer joins against the transcript's
        matching ``turn_complete`` boundary row, instead of pairing markers
        to turns by position (which drifted once a transcript outlived the
        chat session that started it). The human-readable ``content`` prose
        is unchanged either way — old UIs and the legacy-data migration
        script both still rely on its exact shape. Omitted only by callers
        that predate the id; such a marker renders no bubble on read (its
        one-line text still shows).

        One marker per dispatch (backlog #23/#24 D3): ``SubAgentManager
        .send()`` threads the caller's ``initiator`` through ``_QueuedPrompt``
        to this, its one internal notification (immediate dispatch AND a
        later-drained queued one both go through ``_dispatch_prompt_locked``);
        no route fires a second call of its own. Spec 091 deleted the
        ``"user_mention"`` initiator along with the supervise/relay guidance
        line it carried — the one direct user send left is the composer pin
        (``"user_pinned"``).

        ``initiator == "queue_item"`` (spec 079) is a queue item or an
        automation the USER assigned to this sub-agent. Its marker must not
        wake the management agent *here*. The session it lands in already
        carries the item's
        ``[QUEUE ITEM | …]`` row and HEADER_CONTRACT, so a manager woken at
        dispatch time reads a live instruction to do the task and calls
        ``mark_task_complete`` on work its own worker is still doing — the
        manager races the worker it just dispatched, and the dispatcher
        classifies that stray turn as the item's verdict. Stamping
        ``suppress_wake`` leaves exactly one management turn, the one that
        matters: the worker's TERMINAL event, which is never suppressed for
        this initiator (``set_dispatch_initiator`` marks only ``user_pinned``
        keys pinned, and the terminal hooks stamp ``suppress_wake`` only for
        those). The guidance line is written for that later turn, which reads
        this row as history.
        """
        preview = message_preview[:100]
        display_content = f'[Sub-agent] Message sent to {handle}: "{preview}". Transcript: {transcript_path}'
        if initiator == "queue_item" and not self._runs_queue_item(project_id, session_id):
            # An automation the user assigned to this sub-agent: the session
            # runs no queue item, so its wake turn is not offered the task
            # signals and ends with a plain reply.
            content = display_content + (
                " The user assigned this automation to this sub-agent, which"
                " is running it now — do NOT do the task yourself. When the"
                " sub-agent reports back, verify its result."
            )
        elif initiator == "queue_item":
            # Read on the WAKE turn, not now (suppress_wake below). Explicit
            # and imperative on purpose: a weaker manager model otherwise
            # re-does the task itself instead of verifying it (the M3
            # dispatch lesson — an explicit instruction with a reason is
            # obeyed where implicit routing is not).
            content = display_content + (
                " The user assigned this queue item to this sub-agent, which"
                " is running it now — do NOT do the task yourself. When the"
                " sub-agent reports back, verify its result and declare the"
                " outcome with mark_task_complete or mark_task_blocked."
            )
        else:
            content = display_content
        # Spec 195: who started this dispatch, so the chat draws a card for
        # one Orbital or a worker started and keeps the user's own turn
        # inline. Additive; rows written before it have none.
        meta: dict = {"initiator": initiator}
        if dispatch_id:
            meta["dispatch_id"] = dispatch_id
            meta["handle"] = handle
            meta["transcript_path"] = transcript_path
        if content != display_content:
            meta["display_content"] = display_content
        if model:
            meta["model"] = model
        if (initiator in ("user_pinned", "queue_item")
                or initiator.startswith(_WORKER_PREFIX)):
            # worker:<parent> (spec 161): the worker at the top of the session
            # dispatched this; it hears the result, the Orbital loop never wakes.
            # user_pinned (spec 074): while pinned the management LLM takes
            # ZERO turns — not on dispatch either. No supervision guidance:
            # nobody is supervising by design.
            # queue_item (spec 079): the manager DOES supervise, but only
            # once, on the worker's terminal event. Waking it here would set
            # it racing the worker against the queue contract already in this
            # session's history (see the docstring).
            # Either way the marker row still lands in the session JSONL
            # (durable, read by the next management turn); suppress_wake only
            # stops it from starting a loop.
            meta["suppress_wake"] = True
        await self._inject(project_id, content, session_id=session_id,
                           meta=meta, kind=kind)
        # Every physical dispatch passes through here, including a queued
        # prompt drained into an already-warm worker, which gets neither a
        # ``sub_agent.started`` nor the inject route's ack. The project list
        # refetches run-status on it (spec 095).
        self._ws.broadcast(project_id, {
            "type": "sub_agent.dispatched",
            "project_id": project_id,
            "session_id": session_id,
            "handle": handle,
            "initiator": initiator,
            # Spec 195: clears the clock on the user's message that waited
            # in this worker's queue (the inject route returned this id).
            "dispatch_id": dispatch_id,
            # The card's title: exactly the text the marker row stores.
            "preview": preview,
            **({"model": model} if model else {}),
            **({"prompt": prompt} if prompt else {}),
        })

    def _runs_queue_item(self, project_id: str, session_id: str | None) -> bool:
        """Whether a queue item is running in ``session_id`` — a worker-
        assigned item, as opposed to a worker-assigned automation, which is
        dispatched with the same initiator. Unknown (a manager that cannot be
        asked, a failed read) answers True: the queue's wording, as before."""
        get = getattr(self._agent_manager, "get_dispatcher", None)
        if not callable(get) or not session_id:
            return True
        try:
            dispatcher = get(project_id)
            if dispatcher is None:
                return False  # no queue in this project, so no item
            finder = getattr(dispatcher, "_running_item_by_session", None)
            if not callable(finder):
                return True
            return finder(session_id) is not None
        except Exception:
            return True

    async def on_interaction_required(
        self, project_id: str, handle: str, *, interaction_id: str,
        kind: str, prompt: str, options=None, plan=None,
        session_id: str | None = None, form: dict | None = None,
    ) -> None:
        """A sub-agent is blocked on an answer from its management agent.

        This is intentionally provider-neutral.  The transport retains the
        original in-flight request; Orbital only wakes its owning management
        session and gives it the opaque interaction id needed by
        ``agent_message(action="respond")``. ``form`` is the question in the
        one shape every transport translates into (``user_form``): the
        management agent reads every field of it, the user's card draws it.
        """
        from agent_os.agent.transports.user_form import (
            describe_for_manager, respond_guidance)
        detail = prompt or "(no prompt supplied)"
        has_fields = isinstance(form, dict) and (form.get("fields") or form.get("url"))
        if has_fields:
            detail += " " + describe_for_manager(form)
        elif options:
            detail += f" Options: {json.dumps(options, ensure_ascii=False)}"
        if plan:
            detail += f" Plan: {json.dumps(plan, ensure_ascii=False)}"
        if plan or kind.endswith("create_plan"):
            response_guidance = (
                "For a plan, pass selection=\"accept\", "
                "selection=\"reject\" (with message only as an optional "
                "rejection reason), or selection=\"cancel\"."
            )
        elif has_fields:
            response_guidance = respond_guidance(form)
        elif options:
            response_guidance = (
                "Choose the offered option id with selection=\"option-id\"; "
                "for multiple questions use selection={\"question-id\": "
                "[\"option-id\"]}. Use message only when the interaction "
                "explicitly requests free-form text."
            )
        else:
            response_guidance = (
                "For a free-form question, put the answer in message."
            )
        content = (
            f"[Sub-agent] {handle} requires input ({kind}): {detail} "
            f"Respond on the same in-flight request with "
            f"agent_message(action=\"respond\", agent=\"{handle}\", "
            f"interaction_id=\"{interaction_id}\", ...). "
            f"{response_guidance} Do not send a new task."
        )
        meta = {
            "event": "interaction_required",
            "handle": handle,
            "interaction_id": interaction_id,
            "kind": kind,
            # The chat line: the question, never the field dump and answer
            # instructions written for the management agent.
            "display_content": (
                f"[Sub-agent] {handle} requires input ({kind}): {prompt or kind}"),
        }
        # Spec 195: a question from the user's own turn with the worker
        # (pinned) or from a worker another worker dispatched is not Orbital's
        # to answer, by the same rule the terminals use. Stamped here, before
        # the event counts as a wake event (agent_manager._WAKE_EVENTS).
        # The USER answers it, on the approval route: the card goes up as an
        # ``approval.request`` (kind "question"), comes back from
        # ``/pending-approval`` after a reload, and ``/approve`` / ``/deny``
        # resolve it through ``SubAgentManager.respond_to_interaction``.
        card = None
        if (self._is_pinned_dispatch(project_id, handle, session_id)
                or self._parent_for(project_id, handle, session_id)):
            meta["suppress_wake"] = True
            # The card is this question's surface (live, and after a reload
            # while it is open); the chat draws no line for the row.
            meta["answerer"] = "user"
            content = (meta["display_content"]
                       + " The user answers this on its card; do not respond to it.")
            card = {
                "type": "approval.request",
                "project_id": project_id,
                "session_id": session_id,
                "kind": "question",
                "what": f"Sub-agent {handle} asks: {prompt or kind}",
                "tool_name": "question",
                "tool_call_id": interaction_id,
                "tool_args": {
                    # A transport with nothing better names the request kind
                    # as its prompt; that is not words for the user.
                    "prompt": prompt if prompt and prompt != kind else "",
                    **({"form": form} if isinstance(form, dict) else {}),
                    **({"options": options} if options and not isinstance(form, dict) else {}),
                    **({"plan": plan} if plan else {}),
                },
                "source": handle,
                "recent_activity": [],
            }
            self._user_questions[interaction_id] = {
                "key": (project_id, session_id, handle), "card": card}
        await self._inject(
            project_id, content, session_id=session_id, meta=meta)
        if card is not None:
            self._ws.broadcast(project_id, card)
        self._ws.broadcast(project_id, {
            "type": "sub_agent.interaction_required",
            "project_id": project_id,
            "session_id": session_id,
            "handle": handle,
            "interaction_id": interaction_id,
            "kind": kind,
            "prompt": prompt,
            "options": options,
            "plan": plan,
            "form": form,
        })

    async def on_completed(self, project_id: str, handle: str, summary: str,
                           transcript_path: str,
                           *, session_id: str | None = None) -> None:
        """Sub-agent finished its current task."""
        from agent_os.daemon_v2.recap import REPLY_CAP_CHARS

        # Spec 197: a finished turn is the agent's own word that it is not
        # limited (a no-op unless it is).
        from agent_os.daemon_v2.quota_store import note_turn_success
        note_turn_success(handle, self._quota_key(project_id, session_id, handle))
        summary_text = summary[:500] if summary else "(no output)"
        # The chat is one conversation: the manager (and, through the recap
        # block, every later worker) reads the worker's FULL reply off this
        # row — ``_meta.reply`` and the LLM-facing content — while the
        # timeline keeps rendering the short display text.
        reply_text = summary.strip()[:REPLY_CAP_CHARS] if summary else "(no output)"
        # Display split (backend _meta contract, mirrors commit 967237d's
        # fanout join-summary split): display_content is the clean,
        # user-visible marker; the steering guidance below is agent-facing
        # only and must never render in the chat timeline.
        display_content = (
            f"[Sub-agent] {handle} completed. Summary: {summary_text}. "
            f"Transcript: {transcript_path}."
        )
        llm_content = (
            f"[Sub-agent] {handle} completed. Summary: {reply_text}. "
            f"Transcript: {transcript_path}."
        )
        pinned = self._is_pinned_dispatch(project_id, handle, session_id)
        parent = self._parent_for(project_id, handle, session_id)
        if parent:
            # Spec 195: a worker's own dispatch folds the child's reply inside
            # its card; the chat shows no bubble for it, and the parent (not
            # Orbital) reports to the user. Never claim the user saw it.
            guidance = (
                f" {parent} dispatched this task and was given its result to "
                "report to the user; the user has not seen the result in chat."
            )
        elif summary and summary.strip():
            # The sub-agent's full final message is already shown to the user as
            # its own chat bubble (subagent-last-message-display). Re-summarizing
            # it here would duplicate what the user already sees, so steer the
            # management agent toward verifying / advancing instead of echoing.
            guidance = (
                " The user can already see this summary in chat as the sub-agent's "
                "own message — do NOT repeat or re-summarize it. Verify the work if "
                "needed, then continue or reply only with what's new."
            )
        else:
            # No final message → no bubble was shown to the user, so the agent
            # should report the outcome itself rather than stay silent.
            guidance = (
                " The sub-agent produced no final message, so nothing was shown to "
                "the user — briefly tell the user the outcome yourself."
            )
        content = llm_content + guidance
        # An assigned queue item closes on its worker's finish, not on a
        # manager verdict turn (2026-09-05). The row below still lands so the
        # session reads honestly; only the wake is spared.
        queue_settled = self._settle_queue_item(
            project_id, handle, session_id, kind="completed",
            summary=summary_text, transcript_path=transcript_path,
        )
        absorbed = self._absorb_terminal(
            project_id, handle, session_id, kind="completed",
            summary=summary_text, transcript_path=transcript_path,
        )
        if not absorbed:
            # event/kind ride ALONGSIDE the display split (backlog #28 a): a
            # completion landing mid-turn was appended silently, so the
            # management agent only noticed its sub-agent had finished the
            # next time the user typed. Same wake tag as the negative
            # terminals below — display_content stays untouched.
            # suppress_wake (spec 074) is OPT-IN, stamped only for pinned
            # dispatches: the row still lands, the manager never wakes.
            await self._inject(
                project_id, content, session_id=session_id,
                meta={"event": "sub_agent_terminal", "kind": "completed",
                      "display_content": display_content,
                      "reply": reply_text,
                      **({"suppress_wake": True}
                         if (pinned or queue_settled or parent) else {})},
            )
        if pinned:
            self._fire_pinned_terminal_hook(project_id, session_id)
        if parent:
            delivered = (
                f"Your dispatched worker {handle} finished. Its reply is in the "
                "conversation above (labelled assistant). The user has not seen "
                "it, so after checking the work, tell the user what it did or "
                "found."
                if summary and summary.strip() else
                f"Your dispatched worker {handle} finished without a reply. "
                "Check its work, then tell the user the outcome.")
            self._fire_worker_terminal_hook(
                project_id, session_id, parent, child=handle, kind="completed",
                content=delivered)
        self._ws.broadcast(project_id, {
            "type": "sub_agent.completed",
            "project_id": project_id,
            "handle": handle,
            "summary": summary_text,
            "session_id": session_id,
            # The user's own pinned turn ended: no management run follows,
            # so this is the turn's end the phone hears (phone_push.choice).
            **({"pinned": True}
               if self._phone_hears(project_id, handle, session_id) else {}),
        })

    async def on_continued(self, project_id: str, handle: str, summary: str,
                           transcript_path: str,
                           *, session_id: str | None = None,
                           cause: str = "success") -> None:
        """A sub-agent ran a turn nobody dispatched and it ended (spec 129).

        The claude-code CLI runs a turn of its own when a run_in_background
        shell exits. Its end is the worker *continuing*: the row lands in
        the management session with ``kind: "continued"`` and the turn's
        final text as ``reply`` (same shape as ``completed``, so the chat
        renders the worker's bubble on reload — there is no dispatch marker
        for the transcript join to hang it on), but it is never a reply to
        a prompt and never a dispatch boundary. ``suppress_wake`` is always
        stamped: the management LLM is not woken for it; a later wake reads
        what the worker did on its own. Pinned sessions get their quiescence
        kick as for every other suppressed terminal. ``cause`` is
        ``success`` or ``error`` (the reader died mid-turn), never stopped.
        """
        from agent_os.daemon_v2.recap import REPLY_CAP_CHARS

        if cause == "success":
            from agent_os.daemon_v2.quota_store import note_turn_success
            note_turn_success(handle, self._quota_key(project_id, session_id, handle))
        summary_text = summary[:500] if summary else "(no output)"
        reply_text = summary.strip()[:REPLY_CAP_CHARS] if summary and summary.strip() else "(no output)"
        display_content = (
            f"[Sub-agent] {handle} continued. Summary: {summary_text}. "
            f"Transcript: {transcript_path}."
        )
        content = (
            f"[Sub-agent] {handle} continued. Summary: {reply_text}. "
            f"Transcript: {transcript_path}."
            " This turn was started by the sub-agent itself (a background "
            "command it was waiting on finished), not by a message you sent."
        )
        pinned = self._is_pinned_dispatch(project_id, handle, session_id)
        await self._inject(
            project_id, content, session_id=session_id,
            meta={"event": "sub_agent_terminal", "kind": "continued",
                  "handle": handle,
                  "display_content": display_content,
                  "reply": reply_text,
                  "cause": cause,
                  "suppress_wake": True},
        )
        if pinned:
            self._fire_pinned_terminal_hook(project_id, session_id)
        self._ws.broadcast(project_id, {
            "type": "sub_agent.continued",
            "project_id": project_id,
            "handle": handle,
            "summary": summary_text,
            "cause": cause,
            "session_id": session_id,
        })

    async def on_error(self, project_id: str, handle: str, error: str,
                       transcript_path: str,
                       *, session_id: str | None = None,
                       detail: dict | None = None) -> None:
        """Sub-agent encountered an error.

        ``detail`` (spec 193): what the transport knew about the error —
        ``reason`` (an enum such as ``region_unavailable``) and the agent's
        display ``name``. It rides on the durable row's meta and the WS
        event, so the UI can say it in its own words; ``error`` stays the
        agent's own text for the log and the manager.
        """
        extra = {k: v for k, v in (detail or {}).items()
                 if k in ("reason", "name") and isinstance(v, str) and v}
        # Spec 197: a failure on the agent's usage limit records the one
        # limited fact (quota store) and gives the row the reset, computed
        # here once from the reading or the vendor's sentence. The row keeps
        # the vendor's words; the manager gets one short clause ahead of them.
        from agent_os.daemon_v2.quota_store import note_turn_failure
        limit = note_turn_failure(handle, error, reason=extra.get("reason"),
                                  at=datetime.now(timezone.utc).isoformat(),
                                  key=self._quota_key(project_id, session_id, handle))
        if limit is not None:
            extra.update(limit)
        # Spec 113 A2/A3: the reason enum for the ping, and one local log
        # line (the on_failed call sites already log; this path never did).
        telemetry.emit("subagent_failed", {
            "agent": handle, "reason": "runtime_error",
            "stderr_category": classify_stderr(error),
        })
        logger.warning("sub-agent %s stopped with error in %s/%s: %s",
                       handle, project_id, session_id, error)
        clause = f"{_limit_clause(limit['resets_at'])} " if limit is not None else ""
        content = (f"[Sub-agent] {handle} stopped with error: {clause}{error}. "
                   f"Transcript: {transcript_path}")
        pinned = self._is_pinned_dispatch(project_id, handle, session_id)
        parent = self._parent_for(project_id, handle, session_id)
        # A worker that errored out IS the assigned item's outcome: the
        # dispatcher blocks the item with this reason rather than spending a
        # manager turn to reach the same conclusion.
        queue_settled = self._settle_queue_item(
            project_id, handle, session_id, kind="error",
            summary=error, transcript_path=transcript_path,
        )
        absorbed = self._absorb_terminal(
            project_id, handle, session_id, kind="error",
            summary=error, transcript_path=transcript_path,
        )
        if not absorbed:
            # meta.kind (backlog #23 D1): lets _on_loop_done recognize a
            # negative-terminal event in the deferred-message drain and wake
            # the management loop instead of silently appending it.
            await self._inject(
                project_id, content, session_id=session_id,
                meta={"event": "sub_agent_terminal", "kind": "error",
                      **extra,
                      **({"suppress_wake": True}
                         if (pinned or queue_settled or parent) else {})},
            )
        if pinned:
            self._fire_pinned_terminal_hook(project_id, session_id)
        if parent:
            self._fire_worker_terminal_hook(
                project_id, session_id, parent, child=handle, kind="error",
                content=_did_not_finish(handle, error))
        self._ws.broadcast(project_id, {
            "type": "sub_agent.error",
            "project_id": project_id,
            "handle": handle,
            "error": error,
            "session_id": session_id,
            **extra,
            **({"pinned": True}
               if self._phone_hears(project_id, handle, session_id) else {}),
        })

    async def on_failed(self, project_id: str, handle: str, reason: str,
                        *, session_id: str | None = None) -> None:
        """Sub-agent adapter transitioned into broken state (e.g. background_send exception).

        Injects a system message into the management session AND broadcasts
        the failure event. WebSocket-only (the old behavior) meant the
        management agent was never told its dispatch failed and would wait
        on a sub-agent that was already dead
        (TASK-honest-subagent-completion-reporting, path e).
        """
        telemetry.emit("subagent_failed", {
            "agent": handle, "reason": "adapter_broken",
            "stderr_category": classify_stderr(reason),
        })
        logger.warning("sub-agent %s adapter failed in %s/%s: %s",
                       handle, project_id, session_id, reason)
        content = (
            f"[Sub-agent] {handle} failed: {reason}. "
            f"The dispatched task did not complete."
        )
        # No transcript_path parameter on this event — "" defers to the
        # task's dispatch-time path already recorded in the fanout group
        # (FanoutRegistry.absorb_terminal keeps the existing value when
        # passed a falsy transcript_path).
        pinned = self._is_pinned_dispatch(project_id, handle, session_id)
        parent = self._parent_for(project_id, handle, session_id)
        queue_settled = self._settle_queue_item(
            project_id, handle, session_id, kind="failed",
            summary=reason, transcript_path="",
        )
        absorbed = self._absorb_terminal(
            project_id, handle, session_id, kind="failed",
            summary=reason, transcript_path="",
        )
        if not absorbed:
            # meta.kind (backlog #23 D1) — see on_error above.
            await self._inject(
                project_id, content, session_id=session_id,
                meta={"event": "sub_agent_terminal", "kind": "failed",
                      **({"suppress_wake": True}
                         if (pinned or queue_settled or parent) else {})},
            )
        if pinned:
            self._fire_pinned_terminal_hook(project_id, session_id)
        if parent:
            self._fire_worker_terminal_hook(
                project_id, session_id, parent, child=handle, kind="failed",
                content=_did_not_finish(handle, reason))
        self._ws.broadcast(project_id, {
            "type": "sub_agent.failed",
            "project_id": project_id,
            "handle": handle,
            "reason": reason,
            "session_id": session_id,
            **({"pinned": True}
               if self._phone_hears(project_id, handle, session_id) else {}),
        })

    async def on_queue_dropped(self, project_id: str, handle: str, *,
                               why: str,
                               session_id: str | None = None,
                               initiator: str | None = None,
                               dispatch_id: str | None = None) -> None:
        """A queued prompt was discarded before it ever reached the sub-agent.

        Backlog #35a. These rows used to be written through ``on_failed``,
        which was honest in the reason text and wrong in everything around
        it: red failure chrome for what is usually the user's own stop, a
        hardcoded "The dispatched task did not complete." tail claiming a
        dispatch that never happened, and a second colon from nesting one
        reason inside another. Nothing was dispatched and nothing
        malfunctioned — the message simply never left the queue, which is a
        warning, not a failure.

        The reason half is composed by ``SubAgentManager``'s drop sites; the
        parity guard discovers them from source and pins the text this
        produces (``test_every_queue_drop_site_is_marked_and_pinned``).

        Routes through ``_absorb_terminal`` like the other negative terminals
        so a fanout worker's dropped queue still lands in the group's join
        summary rather than a per-worker session it no longer owns; kind maps
        to the same task status ``failed`` did, so the join is unchanged.

        ``initiator`` (spec 074): the DROPPED prompt's own initiator, passed
        by ``_mark_queued_prompts_dropped`` — a queued-but-never-dispatched
        prompt never reached ``set_dispatch_initiator``, so the registry key
        may reflect a different turn. Explicit beats lookup here; ``None``
        falls back to the registry.
        """
        content = f"[Sub-agent] {handle} queued message dropped: {why}."
        if initiator is not None:
            pinned = initiator == "user_pinned"
        else:
            pinned = self._is_pinned_dispatch(project_id, handle, session_id)
        parent = self._parent_for(project_id, handle, session_id, initiator)
        absorbed = self._absorb_terminal(
            project_id, handle, session_id, kind="queue_dropped",
            summary=f"queued message dropped: {why}", transcript_path="",
        )
        if not absorbed:
            # Same wake tag the terminal above carries (backlog #23 D1): the
            # management agent may be awaiting this very message, and a drop
            # it never hears about is the silent-hang class again. The
            # handle's state is broadcast by the event the drop rides along
            # with (stop, send failure, transport end); the only broadcast
            # here is the dispatch id below (spec 195).
            await self._inject(
                project_id, content, session_id=session_id,
                meta={"event": "sub_agent_terminal", "kind": "queue_dropped",
                      **({"suppress_wake": True} if (pinned or parent) else {})},
            )
        if pinned:
            self._fire_pinned_terminal_hook(project_id, session_id)
        if parent:
            self._fire_worker_terminal_hook(
                project_id, session_id, parent, child=handle, kind="queue_dropped",
                content=_did_not_finish(handle, f"queued message dropped: {why}"))
        if dispatch_id:
            # Spec 195: the message that waited never went out; the chat
            # clears the clock it drew from the inject route's queued status.
            self._ws.broadcast(project_id, {
                "type": "sub_agent.queue_dropped",
                "project_id": project_id,
                "session_id": session_id,
                "handle": handle,
                "dispatch_id": dispatch_id,
                "why": why,
            })

    async def on_user_stopped(self, project_id: str, handle: str, *,
                              terminated: list[str] | None = None,
                              session_id: str | None = None) -> None:
        """User pressed the sub-agent stop button (Piece 3 Part D).

        Injects an honest record into the management session — including
        which tracked background work was terminated — and broadcasts so
        every client updates its badge. Loud by design: a kill that
        destroys background work must never be silent.
        """
        content = f"[Sub-agent] {handle} stopped by user."
        if terminated:
            cmds = "; ".join(c[:80] for c in terminated)
            content += (
                f" Terminated {len(terminated)} background process(es): "
                f"{cmds}. This background work did NOT complete."
            )
        # No transcript_path parameter on this event either — "" defers to
        # the task's already-recorded transcript path (see on_failed above).
        pinned = self._is_pinned_dispatch(project_id, handle, session_id)
        parent = self._parent_for(project_id, handle, session_id)
        absorbed = self._absorb_terminal(
            project_id, handle, session_id, kind="stopped",
            summary=content, transcript_path="",
        )
        if not absorbed:
            # meta.kind (backlog #23 D1) — see on_error above.
            await self._inject(
                project_id, content, session_id=session_id,
                meta={"event": "sub_agent_terminal", "kind": "stopped",
                      **({"suppress_wake": True} if (pinned or parent) else {})},
            )
        if pinned:
            self._fire_pinned_terminal_hook(project_id, session_id)
        if parent:
            self._fire_worker_terminal_hook(
                project_id, session_id, parent, child=handle, kind="stopped",
                content=_did_not_finish(handle, "stopped by user"))
        self._ws.broadcast(project_id, {
            "type": "sub_agent.stopped",
            "project_id": project_id,
            "handle": handle,
            "background_terminated": terminated or [],
            "session_id": session_id,
        })

    async def on_turn_interrupted(self, project_id: str, handle: str,
                                  transcript_path: str = "unknown",
                                  *, session_id: str | None = None) -> None:
        """A sub-agent turn ended `interrupted` while the agent stays alive
        (Codex `cancel` approval decision — no teardown ran). Also produced
        by a NativeWorkerAdapter deliberately torn down mid-turn (stop_all /
        user stop — round-3 review IMPORTANT 3): `_background_send` routes
        here instead of `on_error` when the adapter's `_stop_requested` flag
        is set, so a fanout worker stopped on purpose is never reported as
        having failed. The management session may be AWAITING the dispatch
        result; silence here is the Piece-3 Part-C silent-hang class.
        Honest framing: stopped before completing — NOT a completion (no
        result), NOT an error."""
        content = (
            f"[Sub-agent] {handle} was stopped before completing its current "
            f"task (turn interrupted — e.g. an approval denied with stop). "
            f"No result was produced. The agent remains available. "
            f"Transcript: {transcript_path}"
        )
        pinned = self._is_pinned_dispatch(project_id, handle, session_id)
        parent = self._parent_for(project_id, handle, session_id)
        absorbed = self._absorb_terminal(
            project_id, handle, session_id, kind="interrupted",
            summary="turn interrupted before completion",
            transcript_path=transcript_path,
        )
        if not absorbed:
            # Wake tag (backlog #28 b): the docstring above names the silence
            # here the Piece-3 Part-C silent-hang class, and a mid-turn
            # interruption deferred into the management session was exactly
            # that — appended, never processed. kind matches the
            # `_absorb_terminal` call above.
            await self._inject(
                project_id, content, session_id=session_id,
                meta={"event": "sub_agent_terminal", "kind": "interrupted",
                      **({"suppress_wake": True} if (pinned or parent) else {})},
            )
        if pinned:
            self._fire_pinned_terminal_hook(project_id, session_id)
        if parent:
            self._fire_worker_terminal_hook(
                project_id, session_id, parent, child=handle, kind="interrupted",
                content=_did_not_finish(handle, "turn interrupted before completion"))
        self._ws.broadcast(project_id, {
            "type": "sub_agent.turn_interrupted",
            "project_id": project_id,
            "handle": handle,
            "session_id": session_id,
        })

    async def on_background_work_lost(self, project_id: str, handle: str, *,
                                      commands: list[str],
                                      session_id: str | None = None) -> None:
        """A teardown (eviction / project stop / shutdown) terminated live
        tracked background work (Piece 3 Part E). LOUD by contract — silent
        loss recreates the 'completed ≠ done' corruption."""
        cmds = "; ".join(c[:80] for c in commands)
        content = (
            f"[Sub-agent] {handle} teardown terminated "
            f"{len(commands)} live background process(es): {cmds}. "
            f"This background work did NOT complete."
        )
        await self._inject(project_id, content, session_id=session_id)
        self._ws.broadcast(project_id, {
            "type": "sub_agent.background_lost",
            "project_id": project_id,
            "handle": handle,
            "commands": commands,
            "session_id": session_id,
        })

    async def on_thread_update(self, project_id: str, handle: str,
                               *, claude_session_id: str,
                               model: str | None = None,
                               session_id: str | None = None,
                               proc_pid: int | None = None,
                               proc_create_time: float | None = None,
                               rollout_path: str | None = None) -> None:
        """A sub-agent turn completed carrying its resume identity.

        Routes to AgentManager, which persists the ``(SessionKey, handle)``
        record into the management session's meta rows
        (TASK-resume-persistence). ``proc_pid``/``proc_create_time`` (Piece 3
        Part F) anchor the live process so a later resume can detect a
        still-live attachment. Not a user-facing event — no injection,
        no broadcast.
        """
        if self._agent_manager is None:
            return
        try:
            self._agent_manager.record_sub_agent_thread(
                project_id, handle,
                claude_session_id=claude_session_id, model=model,
                session_id=session_id,
                proc_pid=proc_pid, proc_create_time=proc_create_time,
                rollout_path=rollout_path,
            )
        except Exception:
            logger.exception(
                "record_sub_agent_thread failed for %s/%s", project_id, handle,
            )

    async def _inject(self, project_id: str, content: str,
                      *, session_id: str | None = None,
                      meta: dict | None = None,
                      kind: str | None = None) -> None:
        """Inject a system message into the management agent's session.

        ``session_id`` carries the management session that owns this sub-agent
        so the push lands under the correct SessionKey (the handle that ran
        the dispatch). Without it, inject_system_message defaults to the
        single-loop sentinel and can miss a non-default management session.

        ``meta``, when given, is forwarded to ``inject_system_message`` as
        structured ``_meta`` on the appended record (e.g. the dispatch_id
        join key — TASK-dispatch-id-pairing). Omitted entirely (not passed
        as an explicit ``None``) when absent, so callers with a narrower
        ``inject_system_message`` signature are unaffected.
        """
        if self._agent_manager is None:
            return
        try:
            kwargs = {"session_id": session_id}
            if meta:
                kwargs["meta"] = meta
            if kind:
                kwargs["kind"] = kind
            await self._agent_manager.inject_system_message(project_id, content, **kwargs)
        except Exception as e:
            logger.warning("Failed to inject lifecycle message for %s: %s", project_id, e)
