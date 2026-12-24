# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1206: the prompts say when to search the project's other sessions.

Agents almost never called ``list_sessions`` / ``read_session`` (6 of 333
session logs in one project), and a pinned worker was handed only the path
of this chat's JSONL under "Previous session logs", so it grepped that one
file for other conversations. Each recipient is told about the search only
when it actually holds the tools:

- the manager (its registry registers both) gets a bullet in the memory
  section; a fanout worker (no session tools) does not;
- a worker dispatched on a top-of-session turn (the user's pin, a queue
  item) whose live seat token the Orbital MCP endpoint serves the tools to
  gets the "of this chat" header and the search line in its path block;
  every other dispatch keeps today's block byte for byte.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI

from agent_os.agent.prompt_builder import Autonomy, PromptBuilder, PromptContext
from agent_os.daemon_v2.dispatch_tools import (
    SERVER_NAME,
    SESSION_TOOL_NAMES,
    DispatchContext,
    attach_dispatch_server,
    session_search_note,
)
from agent_os.daemon_v2.recap import (
    SOURCE_LOGS_HEADER,
    SOURCE_LOGS_HEADER_THIS_CHAT,
    format_source_logs,
)
from agent_os.onboarding.text_clean import clean_user_text

SID = "proj_r_1a2b3c4d"
CHAT_LOG = "/ws/orbital/sessions/proj_r_1a2b3c4d.jsonl"
SEARCH_WORDS = "list_sessions"


# ---------------------------------------------------------------------------
# The worker's line
# ---------------------------------------------------------------------------


def test_note_names_the_tools_and_server_the_endpoint_serves():
    note = session_search_note()
    assert note == (
        "- The user's other conversations, in any project: when you need something "
        "from an earlier one that the project notes do not answer (a past "
        "decision, something the user said before, earlier work on the same "
        "topic), search them with the `list_sessions` tool of the `orbital` MCP "
        "server and a `grep` term, not by reading their log files, then open the "
        "match with `read_session`.")
    assert SESSION_TOOL_NAMES == ("list_sessions", "read_session")
    assert SERVER_NAME == "orbital"
    # One line, so the block stays a header plus "- " bullets.
    assert "\n" not in note


def test_block_with_search_says_this_chat_and_ends_with_the_line():
    text = format_source_logs([("Orbital chat log", CHAT_LOG)],
                              session_search=session_search_note())
    assert text == (
        "Previous session logs of this chat — read only when you need earlier "
        "details:\n\n"
        f'- Orbital chat log: "{CHAT_LOG}"\n'
        f"{session_search_note()}\n\n")
    assert text.startswith(SOURCE_LOGS_HEADER_THIS_CHAT)


def test_block_without_search_is_todays_block():
    text = format_source_logs([("Orbital chat log", CHAT_LOG)])
    assert text == (
        "Previous session logs — read only when you need earlier details:\n\n"
        f'- Orbital chat log: "{CHAT_LOG}"\n\n')
    assert SEARCH_WORDS not in text


def test_no_entries_still_render_nothing_even_with_search():
    assert format_source_logs([], session_search=session_search_note()) == ""


def test_imported_sessions_still_strip_the_whole_block():
    """onboarding/text_clean and session_import key on the "Previous session
    logs" prefix and strip "- " lines: the new header and line must not
    leak into an imported session's user text."""
    block = format_source_logs([("Orbital chat log", CHAT_LOG)],
                               session_search=session_search_note())
    assert block.startswith("Previous session logs")
    assert clean_user_text(block + "what did we pick?").text == "what did we pick?"


# ---------------------------------------------------------------------------
# Per dispatch: who gets the line
# ---------------------------------------------------------------------------


class _Session:
    def __init__(self, rows=(), filepath=CHAT_LOG):
        self.rows = list(rows)
        self.sub_agent_thread_history = {}
        self.sub_agent_threads = {}
        self.filepath = filepath

    def get_messages(self):
        return list(self.rows)


def _manager(*, serves=True):
    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
    observer = MagicMock(on_message_routed=AsyncMock())
    mgr = SubAgentManager(process_manager=MagicMock(), lifecycle_observer=observer)
    mgr._dispatch_async = AsyncMock()
    session = _Session()
    mgr._session_resolver = lambda pid, sid: session
    mgr._serves_session_tools = serves
    mgr._dispatch_tokens["tok-seat"] = DispatchContext(
        "proj", SID, "codex", agents=("codex", "claude-code"))
    mgr._dispatch_tokens["tok-below"] = DispatchContext(
        "proj", SID, "codex", can_dispatch=False, connectors=("gmail",))
    return mgr


def _adapter(token=None):
    return SimpleNamespace(_resume_status=("resumed", None), _dispatch_token=token)


def _prompt(message, initiator):
    from agent_os.daemon_v2.sub_agent_manager import _QueuedPrompt
    return _QueuedPrompt(message=message, dispatch_id="d9",
                         transcript_path="/ws/orbital/sub_agents/codex/t1.jsonl",
                         initiator=initiator)


async def _sent(mgr, adapter, initiator, message="what did we pick?"):
    await mgr._dispatch_prompt_locked(adapter, _prompt(message, initiator),
                                      "proj", SID, "codex")
    return mgr._dispatch_async.await_args.args[3]


@pytest.mark.asyncio
@pytest.mark.parametrize("initiator", ["user_pinned", "queue_item"])
async def test_top_of_session_seat_holder_gets_the_search_line(initiator):
    sent = await _sent(_manager(), _adapter("tok-seat"), initiator)
    assert sent == format_source_logs(
        [("Orbital chat log", CHAT_LOG)],
        session_search=session_search_note()) + "what did we pick?"


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "manager_dispatch",   # a worker pinned earlier, now dispatched by Orbital
    "no_token",           # pipe/PTY, a failed mount, no endpoint
    "revoked_token",      # the token was revoked (mount failed, adapter stopped)
    "connectors_only",    # a worker below the seat with shared connectors
    "not_served",         # the endpoint serves no session tools
])
async def test_a_worker_without_the_tools_keeps_todays_block(case):
    mgr = _manager(serves=case != "not_served")
    token = {"no_token": None, "revoked_token": "tok-gone",
             "connectors_only": "tok-below"}.get(case, "tok-seat")
    initiator = "management_agent" if case == "manager_dispatch" else "user_pinned"
    sent = await _sent(mgr, _adapter(token), initiator)
    assert sent == format_source_logs([("Orbital chat log", CHAT_LOG)]) + "what did we pick?"
    assert SEARCH_WORDS not in sent and "read_session" not in sent


@pytest.mark.asyncio
async def test_a_worker_dispatched_by_another_worker_keeps_todays_block():
    sent = await _sent(_manager(), _adapter("tok-seat"), "worker:claude-code")
    assert SEARCH_WORDS not in sent
    assert sent.startswith(SOURCE_LOGS_HEADER)


def test_attach_marks_whether_the_endpoint_serves_session_tools(monkeypatch):
    monkeypatch.setenv("AGENT_OS_PORT", "8541")
    with_am, without_am = SimpleNamespace(), SimpleNamespace()
    attach_dispatch_server(FastAPI(), with_am, agent_manager=MagicMock())
    attach_dispatch_server(FastAPI(), without_am)
    assert with_am._serves_session_tools is True
    assert without_am._serves_session_tools is False


def test_a_fresh_sub_agent_manager_offers_no_search_until_attached():
    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
    mgr = SubAgentManager(process_manager=MagicMock())
    mgr._dispatch_tokens["t"] = DispatchContext("p", "s", "codex")
    assert mgr._offers_session_search(_adapter("t"), "user_pinned") is False


# ---------------------------------------------------------------------------
# The manager's system prompt
# ---------------------------------------------------------------------------


def _ctx(tool_names, **kw):
    base = dict(workspace="/tmp/ws-1206", model="m", autonomy=Autonomy.HANDS_OFF,
                enabled_agents=[], tool_names=tool_names, os_type="macos",
                datetime_now="2026-12-06T00:00:00")
    base.update(kw)
    return PromptContext(**base)


MANAGER_BULLET = (
    "- Earlier conversations: when you need something from one that these files do\n"
    "  not answer (a past decision, something the user said before, earlier work on\n"
    "  the same topic), search the user's other conversations, in any project, with\n"
    "  `list_sessions` and a `grep` term, then open the match with `read_session`.\n"
)


def test_manager_memory_section_ends_sources_with_the_search_bullet():
    memory = PromptBuilder()._memory(_ctx(["read", "grep", "list_sessions", "read_session"]))
    archive_end = "  Never read an archive file whole.\n"
    assert archive_end + MANAGER_BULLET + "\nDeliverables the user will keep" in memory


def test_manager_bullet_is_static_across_turns():
    pb = PromptBuilder()
    names = ["read", "list_sessions", "read_session"]
    a = pb._memory(_ctx(names, datetime_now="2026-12-06T00:00:00", context_usage_pct=0.1))
    b = pb._memory(_ctx(names, datetime_now="2026-12-07T09:30:00", context_usage_pct=0.8))
    assert a == b


def test_a_registry_without_the_tools_keeps_todays_memory_section():
    memory = PromptBuilder()._memory(_ctx(["read", "grep", "shell"]))
    assert SEARCH_WORDS not in memory and "read_session" not in memory
    assert "  Never read an archive file whole.\n\nDeliverables the user will keep" in memory


def test_quick_tasks_prompt_is_unchanged():
    memory = PromptBuilder()._memory(_ctx(["read", "list_sessions", "read_session"],
                                          is_scratch=True))
    assert SEARCH_WORDS not in memory


def test_fanout_worker_prompt_does_not_mention_session_search(tmp_path):
    """The prompt a real fanout worker is built with (native_worker): its
    registry has no session tools, so the bullet must not appear."""
    from agent_os.agent.tools.registry import ToolRegistry
    from agent_os.agent.tools.read import ReadTool
    from agent_os.daemon_v2.native_worker import NativeWorkerAdapter, WorkerDeps

    registry = ToolRegistry()
    registry.register(ReadTool(workspace=str(tmp_path)))
    deps = WorkerDeps(provider=SimpleNamespace(model="m"), workspace=str(tmp_path),
                      project_id="p", parent_session_id="parent",
                      make_tool_registry=lambda a, f, h: registry)
    adapter = NativeWorkerAdapter(deps=deps, handle="worker:f-1", display_name="t",
                                  allowed_paths=None, forbidden_paths=None)
    ctx = adapter._loop._context_manager._base_ctx
    cached, semi, _ = PromptBuilder(workspace=str(tmp_path)).build(ctx)
    assert SEARCH_WORDS not in cached + semi
