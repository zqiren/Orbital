# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pinned-chat consolidation triggers (spec 074 §3.5).

While a chat session is pinned to a sub-agent the management LLM takes zero
turns, so the manager-loop consolidation triggers (turn count, token
pressure, session end) never run. This module owns the two replacement
triggers that keep Layer-1 tidy for pinned exchanges:

1. **Unpin / retarget** — the sessions PATCH route calls ``trigger()``
   whenever the dropdown moves away from the current worker. Always fires;
   nothing user-facing awaits it (the incoming worker is briefed by the
   transcript recap, which does not depend on this pass).
2. **Quiescence** — every pinned terminal event (completed, errored,
   stopped, …) starts/resets a timer (default 600s) via
   ``note_pinned_terminal`` (wired to ``LifecycleObserver``'s
   ``pinned_terminal_hook``); a new pinned dispatch cancels it via
   ``note_pinned_dispatch``. On expiry with no new dispatch the pass fires
   once per quiet period. Covers long pins at natural pauses and abandoned
   sessions — deliberately NO trigger on session close/delete.

Per-completion passes were rejected by design (every pinned message is a
dispatch — that would be one LLM pass per exchange). The pass itself is
``run_session_end_routine``, run as a single-flight detached task with a
dirty flag: a trigger landing during a running pass coalesces into exactly
one re-run. Pinned workers write memory files directly, so this is where
what they appended gets tidied. It is single-flight per PROJECT, so it never
overlaps a manager pass.

The model step is the same one the management agent's pass uses: a turn of
the project's Memory session, on Orbital's own key, never on the pinned
worker (that would spend the user's subscription). It starts only when
DECISIONS or LESSONS is over its soft budget and the project's last model run
is old enough (``memory_editor.EDITOR_AUTO_INTERVAL_S``). A project with no
key gets the rules only. A pass with nothing to do reads the four files and
returns; it builds no provider and loads no session.
"""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

# Default quiet period before a consolidation fires (spec 074: 10 minutes).
DEFAULT_QUIESCENCE_S = 600.0


class PinnedConsolidationCoordinator:
    """Owns the quiescence timers, single-flight passes, and dirty flags.

    One instance per daemon, constructed and wired in
    ``agents_v2.configure``. All entry points are synchronous, cheap, and
    never raise — a consolidation trigger must never break a dispatch or a
    PATCH.
    """

    def __init__(self, agent_manager, project_store, *,
                 quiescence_s: float = DEFAULT_QUIESCENCE_S):
        self._agent_manager = agent_manager
        self._project_store = project_store
        self._quiescence_s = quiescence_s
        # (project_id, session_id) -> pending quiescence timer task.
        self._timers: dict[tuple[str, str | None], asyncio.Task] = {}
        # Keys with a pass currently running (single-flight).
        self._running: set[tuple[str, str | None]] = set()
        # Keys re-triggered while running — exactly one re-run after.
        self._dirty: set[tuple[str, str | None]] = set()
        # Strong refs to detached pass tasks (asyncio keeps only weak ones).
        self._pass_tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------
    # Trigger entry points
    # ------------------------------------------------------------------

    def note_pinned_dispatch(self, project_id: str,
                             session_id: str | None) -> None:
        """A new pinned dispatch — the exchange is active; cancel the timer."""
        self._cancel_timer((project_id, session_id))

    def note_pinned_terminal(self, project_id: str,
                             session_id: str | None) -> None:
        """A pinned dispatch reached a terminal state — start/reset the timer."""
        key = (project_id, session_id)
        self._cancel_timer(key)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No event loop (sync test harness) — quiescence simply disarmed.
            return
        task = loop.create_task(self._quiescence_wait(key))
        self._timers[key] = task

    def trigger(self, project_id: str, session_id: str | None,
                reason: str) -> None:
        """Fire a consolidation pass now, as a detached single-flight task.

        Used by the unpin/retarget PATCH (always) and by the quiescence
        timer on expiry. A trigger during a running pass sets the dirty flag
        for one re-run instead of stacking passes.
        """
        key = (project_id, session_id)
        self._cancel_timer(key)
        if key in self._running:
            self._dirty.add(key)
            logger.info(
                "pinned consolidation for %s/%s already running "
                "(trigger=%s) — marked dirty for one re-run",
                project_id, session_id, reason,
            )
            return
        self._running.add(key)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._running.discard(key)
            logger.warning(
                "pinned consolidation trigger (%s) for %s/%s outside an "
                "event loop — skipped", reason, project_id, session_id,
            )
            return
        task = loop.create_task(self._run_guarded(key, reason))
        self._pass_tasks.add(task)
        task.add_done_callback(self._pass_tasks.discard)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _cancel_timer(self, key: tuple[str, str | None]) -> None:
        task = self._timers.pop(key, None)
        if task is not None and not task.done():
            task.cancel()

    async def _quiescence_wait(self, key: tuple[str, str | None]) -> None:
        try:
            await asyncio.sleep(self._quiescence_s)
        except asyncio.CancelledError:
            return
        self._timers.pop(key, None)
        self.trigger(key[0], key[1], reason="quiescence")

    async def _run_guarded(self, key: tuple[str, str | None],
                           reason: str) -> None:
        """Run one pass; on completion honor the dirty flag with one re-run.

        The caller has already claimed the ``_running`` slot for ``key``.
        """
        try:
            await self._run_pass(key, reason)
        except Exception:
            logger.exception(
                "pinned consolidation pass failed for %s/%s (trigger=%s)",
                key[0], key[1], reason,
            )
        finally:
            self._running.discard(key)
        if key in self._dirty:
            self._dirty.discard(key)
            self.trigger(key[0], key[1], reason=f"{reason}+dirty")

    async def _run_pass(self, key: tuple[str, str | None],
                        reason: str) -> None:
        from agent_os.agent.workspace_files import (
            WorkspaceFileManager,
            run_session_end_routine,
        )

        project_id, session_id = key
        # A session with no project (Quick Tasks, the hidden scratch project)
        # keeps no project memory: nothing to tidy (2026-11-29).
        project = self._project_store.get_project(project_id) if self._project_store else None
        if isinstance(project, dict) and project.get("is_scratch"):
            logger.info(
                "pinned consolidation (%s) skipped for %s/%s: no project memory "
                "for Quick Tasks", reason, project_id, session_id,
            )
            return
        workspace = project.get("workspace") if isinstance(project, dict) else None
        if not workspace:
            logger.info("pinned consolidation (%s) skipped for %s/%s: no such project",
                        reason, project_id, session_id)
            return

        async def run_turn(task_text: str):
            return await self._agent_manager.run_memory_turn(
                project_id, task_text, trigger="over_budget")

        # Keyless project (the user skipped Orbital's own key and talks to
        # workers directly): no model to run, the rules still do.
        ready = getattr(self._agent_manager, "manager_ready", None)
        keyless = callable(ready) and ready(project_id) is False
        logger.info(
            "pinned consolidation pass starting for %s/%s (trigger=%s%s)",
            project_id, session_id, reason,
            ", rules only: no management-agent key configured" if keyless else "",
        )
        outcome = await run_session_end_routine(
            session=None,
            provider=None,
            workspace_files=WorkspaceFileManager(workspace),
            session_uuid=session_id or "",
            bypass_idempotency=True,
            project_id=project_id,
            list_sessions=lambda: self._agent_manager.list_sessions(project_id),
            run_turn=None if keyless else run_turn,
            index_buys_a_run=False,
        )
        logger.info(
            "pinned consolidation pass done for %s/%s: %s",
            project_id, session_id, outcome,
        )
