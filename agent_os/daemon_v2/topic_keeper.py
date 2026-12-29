# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Runs the small jobs that keep topics in order (``agent/topic_tidy``).

After a round, never on a clock, and one run per project at a time. With an
Orbital key the jobs run on it, one after the other. Without one the agent
pinned to the chat answers a single question per round, on the account it is
set up with: a one-off session in an empty folder of its own that sees the
notes of that job and nothing of the chat (``SubAgentManager.ask_once``). A
merge the user clicked goes on until it is done, with the old notes still to
sort first; a click on Sort does not lift the one per round. A terminal agent
returns no answer and is not asked; the notes wait.

The first time a project's old notes are sorted, the chat gets one line that
says so and where the copy is. A very large project is asked about first.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import tempfile
from datetime import datetime, timezone

from agent_os.agent import topic_import, topic_move, topic_rules, topic_tidy, topics
from agent_os.agent.context import MEMORY_TIDY_KIND

logger = logging.getLogger(__name__)

JOBS_PER_ROUND = 40               # with a key; a guard, not a target
JOBS_PER_MERGE = 400              # the user clicked: go on until it is done
MAX_FAILURES = 6                  # useless answers in a row before a run stops
ANSWER_TIMEOUT_S = 600.0
NO_RESPONSE = "(no response)"     # what a transport returns for a turn without a reply, a used-up plan too
# The lesser model, for the agents where Orbital knows one. The others keep their own.
MODELS = {"claude-code": "sonnet", "codex": "gpt-6.2-sol"}

ASK = {
    "en": ("This project has about {tokens} tokens of older memory notes. Orbital can sort them into "
           "topics; this uses {payer}. Sort them now?",
           "Sort them", "Leave them",
           "A full copy is already in `{backup}`. If you leave them, agents keep reading the older notes "
           "in DECISIONS.md and LESSONS.md, and new notes go into topics. You can start the sorting "
           "later from the project page.",
           "your Orbital model key", "the account {agent} is set up with"),
    "zh": ("这个项目有约 {tokens} token 的旧记忆。Orbital 可以把它们按主题整理，整理要读一遍这些记忆，"
           "用量计入{payer}。现在整理吗？",
           "整理", "先不整理",
           "完整备份已经在 `{backup}`。不整理的话，Agent 继续从 DECISIONS.md 和 LESSONS.md 读旧记忆，"
           "新记忆按主题存放。以后可以在项目页开始整理。",
           "你配置的模型 key", "你为 {agent} 设置的账号"),
}


class TopicKeeper:
    def __init__(self, manager):
        self._am = manager
        self._running: dict[str, str] = {}     # project -> the job it is at, "" before the first

    # -- called by the manager ------------------------------------------------

    def after_round(self, project_id: str, session_id: str | None, handle: str = "") -> None:
        """A round ended and its record is written. ``handle``: the agent
        pinned to the chat, when it was its round. Cheap, never raises."""
        try:
            workspace = self._workspace(project_id)
            if not topics.active(workspace) or project_id in self._running:
                return
            self._running[project_id] = ""
            task = asyncio.ensure_future(self._run(project_id, session_id, workspace, handle))
            self._am._background_tasks.add(task)
            task.add_done_callback(self._am._background_tasks.discard)
        except Exception:  # noqa: BLE001 — upkeep never breaks a round
            self._running.pop(project_id, None)
            logger.warning("memory upkeep of %s not started", project_id, exc_info=True)

    def _workspace(self, project_id: str) -> str:
        store = self._am._project_store
        project = store.get_project(project_id) if store else None
        if not isinstance(project, dict) or project.get("is_scratch"):
            return ""
        workspace = project.get("workspace")
        return workspace if isinstance(workspace, str) else ""

    async def merge_runs_on(self, project_id: str, handle: str) -> str | None:
        """Who would merge other agents' notes: "" for Orbital's key, the
        pinned agent, or None when neither can."""
        if self._am.manager_ready(project_id):
            return ""
        return await self._pinned_worker(handle) or None

    def running(self, project_id: str) -> bool:
        return project_id in self._running

    def sorting_old(self, project_id: str) -> bool:
        """Is the run at the project's own old notes, or about to begin?"""
        job = self._running.get(project_id)
        return job is not None and (job == "" or job.startswith(topic_tidy.OLD_NOTES_JOBS))

    # -- one run --------------------------------------------------------------

    async def _run(self, project_id: str, session_id: str | None, workspace: str,
                   handle: str) -> None:
        from agent_os.agent import memory_editor
        try:
            if topics.read_state(workspace).get("told") is False:      # ``topic_pages`` has just changed it
                await self._say_started(project_id, session_id, workspace)
            if topic_tidy.paused(workspace):
                return
            job = await asyncio.to_thread(topic_tidy.next_job, workspace)
            asking = await asyncio.to_thread(topic_tidy.ask_first, workspace)
            if job is None and not asking:
                return
            keyed = bool(self._am.manager_ready(project_id))
            worker = "" if keyed else await self._pinned_worker(handle)
            if not keyed and not worker:
                return
            if asking:
                await self._ask_user(project_id, workspace, worker)
            if job is None or not memory_editor.claim(workspace):
                return
            try:
                ask = await self._key(project_id, workspace, session_id) if keyed else self._agent(worker, workspace)
                n = failures = 0
                while job is not None and ask is not None:
                    if keyed and self._over_budget(project_id, workspace):
                        break
                    self._running[project_id] = job.key
                    if job.key.startswith(topic_tidy.OLD_NOTES_JOBS):
                        await self._say_started(project_id, session_id, workspace, worker)
                    done = await topic_tidy.run_job(workspace, job, ask)
                    logger.info("memory upkeep of %s: %s %s (%s)", project_id, job.key,
                                "done" if done else "failed", worker or "Orbital's key")
                    if job.key == topic_rules.KEY:
                        await asyncio.to_thread(topic_rules.ended, workspace)
                    n += 1
                    failures = 0 if done else failures + 1
                    # Read each time: the click can come while a run is going.
                    merge = await asyncio.to_thread(topic_import.merging, workspace)
                    clicked = merge or await asyncio.to_thread(topic_rules.asked, workspace)
                    if not done and (job.unanswered or failures >= MAX_FAILURES):
                        break
                    if n >= (JOBS_PER_MERGE if clicked else JOBS_PER_ROUND if keyed else 1):
                        break
                    job = await asyncio.to_thread(topic_tidy.next_job, workspace)
            finally:
                memory_editor.release(workspace)
        except Exception:  # noqa: BLE001 — nothing was changed by half
            logger.warning("memory upkeep of %s stopped", project_id, exc_info=True)
        finally:
            try:
                with contextlib.suppress(OSError):
                    await asyncio.to_thread(topic_rules.ended, workspace)
            finally:
                self._running.pop(project_id, None)

    # -- who answers -----------------------------------------------------------

    async def _pinned_worker(self, handle: str) -> str:
        """The pinned agent, when it can answer a one-off question; else ""."""
        subs = self._am._sub_agent_manager
        slug = handle.split(":", 1)[0]
        return slug if slug and subs is not None and \
            await asyncio.to_thread(subs.can_ask_once, slug, memory=True) is True else ""

    def _agent(self, slug: str, workspace: str):
        async def ask(prompt: str) -> str:
            # A folder per question: what an agent keeps by folder reaches no
            # other project. Windows can hold a file for a moment after the stop.
            with tempfile.TemporaryDirectory(prefix="orbital-memory-", ignore_cleanup_errors=True) as folder:
                reply = await asyncio.wait_for(
                    self._am._sub_agent_manager.ask_once(
                        slug, prompt, cwd=folder, model=MODELS.get(slug), ledger_workspace=workspace),
                    ANSWER_TIMEOUT_S)
            return "" if reply == NO_RESPONSE else reply
        return ask

    def _agent_name(self, slug: str) -> str:
        return getattr(self._am._sub_agent_manager._registry.get(slug), "name", slug)

    async def _key(self, project_id: str, workspace: str, session_id: str | None):
        config = await self._am._abuild_agent_config_from_project(project_id)
        provider, _fallbacks, _utility, _info = self._am._build_llm_providers(config)
        if provider is None:
            return None

        async def ask(prompt: str) -> str:
            response = await asyncio.wait_for(
                provider.complete([{"role": "user", "content": prompt}]), ANSWER_TIMEOUT_S)
            self._count(provider, response, workspace, session_id)
            return response.text or ""
        return ask

    @staticmethod
    def _count(provider, response, workspace: str, session_id: str | None) -> None:
        """What the call cost, in the project's ledger with Orbital's own."""
        try:
            from agent_os.budget.ledger import SOURCE_MANAGEMENT, LedgerEvent, append_event
            from agent_os.budget.normalize import ProviderSemantics, normalize_usage
            append_event(workspace, LedgerEvent(
                session_id=session_id or "", source=SOURCE_MANAGEMENT,
                provider=getattr(provider, "provider", "unknown"),
                model=getattr(provider, "model", "unknown"),
                usage=normalize_usage(response.usage, ProviderSemantics.from_sdk(
                    getattr(provider, "sdk", None)))))
        except Exception:  # noqa: BLE001 — the answer still counts
            logger.warning("memory upkeep: usage not recorded", exc_info=True)

    def _over_budget(self, project_id: str, workspace: str) -> bool:
        from agent_os.budget.guard import evaluate_budget
        cfg = self._am.build_budget_config(project_id)
        return bool(evaluate_budget(workspace, cfg, fx_rates=cfg.get("fx_rates")).tripped)

    # -- what the user sees ----------------------------------------------------

    async def _row(self, project_id: str, session_id: str | None, row: dict) -> None:
        from agent_os.utils.file_lock import retry_session_lock
        row["timestamp"] = datetime.now(timezone.utc).isoformat()
        await retry_session_lock(
            lambda: self._am.persist_mention_message(project_id, session_id, row))

    async def _say_started(self, project_id: str, session_id: str | None, workspace: str,
                           worker: str = "") -> None:
        """The one line: memory is being organized, on whose account when
        ``worker`` does it, and a copy exists. A merge clicked before any chat
        has none to say it in; the next round says it."""
        if not session_id:
            return
        state = topics.read_state(workspace)
        if state.get("told") or not state.get("backup"):
            return
        folder = f"orbital/{state['backup']}"
        agent = self._agent_name(worker) if worker else ""
        account = f", on the account {agent} is set up with" if agent else ""
        await self._row(project_id, session_id, {
            "role": "system", "source": "daemon", "_kind": MEMORY_TIDY_KIND,
            "content": f"Organizing this project's memory by topic{account}. A full copy is in {folder}.",
            "_meta": {"event": "memory_tidy", "outcome": "topics_started", "backup": folder,
                      **({"agent": agent} if agent else {})}})
        topics.update_state(workspace, told=True)

    async def _ask_user(self, project_id: str, workspace: str, worker: str) -> None:
        """The one question, as an ask of the project: on the To-do page, in
        no conversation. No conversation asked it, and the round that happened
        to end first may be a scheduled run nobody is reading."""
        from agent_os.agent import asks
        from agent_os.api.routes.agents_v2 import _card_lang
        state = topics.read_state(workspace)
        if state.get("ask"):
            return
        project = self._am._project_store.get_project(project_id)
        question, yes, no, detail, key, account = ASK[_card_lang(project)]
        tokens = round(topic_move.pending_tokens(workspace), -4)
        payer = account.format(agent=self._agent_name(worker)) if worker else key
        text = f"{question.format(tokens=f'{tokens:,}', payer=payer)} options: {yes} | {no}"
        opened = await asyncio.to_thread(
            asks.open_ask, topics.orbital_dir(workspace), text,
            detail=detail.format(backup=f"orbital/{state.get('backup')}"))
        if opened is None:
            return
        topics.update_state(workspace, ask={"id": opened.id, "yes": yes, "no": no})
        ws = getattr(self._am, "_ws", None)
        if ws is not None:
            ws.broadcast(project_id, {"type": "workbench.changed", "project_id": project_id})


def answered(workspace: str, ask_id: str, words: str) -> bool:
    """The user answered the question with one of its two buttons: remember
    it. False for any other ask, and for words of their own, which go to the
    agent like any message."""
    ask = topics.read_state(workspace).get("ask") if topics.active(workspace) else None
    if not isinstance(ask, dict) or ask.get("id") != (ask_id or "").lower():
        return False
    said = " ".join((words or "").split()).strip(" .。!！").lower()
    for option, value in ((ask["yes"], True), (ask["no"], False)):
        if said == option.lower():
            topics.update_state(workspace, sort_ok=value)
            return True
    return False
