# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1130 item 3: the model cleanup run (the Memory session) is for DECISIONS,
LESSONS and INDEX only, and:

a. every call's prompt is the shared prefix plus only the CURRENT run's rows
   (earlier runs stay on disk in the transcript, never replayed);
b. an entry the run removes from a live file without archiving it is moved
   to that file's archive by the daemon (pinned entries come back);
c. after a run that changed nothing, no re-run until the over-budget file
   has grown by 10% of its size at that run (the three-hour interval and the
   delta gate stay); a run that failed is retried after an hour.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from agent_os.agent import memory_editor as E
from agent_os.agent import memory_entries as M
from agent_os.agent import state_blocks
from agent_os.agent import workspace_files as WF
from agent_os.agent.context import ContextManager
from agent_os.agent.loop import AgentLoop
from agent_os.agent.prompt_builder import Autonomy, PromptContext
from agent_os.agent.providers.types import LLMResponse, StreamChunk, TokenUsage
from agent_os.agent.session import Session
from agent_os.agent.tools.base import ToolResult
from agent_os.agent.workspace_files import WorkspaceFileManager, run_session_end_routine

TODAY = "2026-11-30"


def _bullet(text, eid, day="2026-09-01", tag=""):
    t = f" tag:{tag}" if tag else ""
    return f"- {text}\n  <!--mem id:{eid} created:{day} touched:{day}{t}-->"


DECISIONS = "# DECISIONS\n\n" + "\n".join([
    _bullet("TabTin → watchlist", "tabtin") + "\n  **Chose:** A.",
    _bullet("PenguinHarness → watchlist", "penguin"),
    _bullet("Pinned rule", "pinrule", tag="pinned"),
    _bullet("Old pricing: per seat", "price1"),
    _bullet("Older pricing: per project", "price0"),
]) + "\n"


@pytest.fixture(autouse=True)
def _clean():
    E._RUNNING.clear()
    WF._completed_session_ends.clear()
    yield
    E._RUNNING.clear()


@pytest.fixture
def wf(tmp_path):
    w = WorkspaceFileManager(str(tmp_path))
    w.write("state", "## Now\n" + _bullet("focus: launch", "a1") + "\n")
    w.write("decisions", DECISIONS)
    w.write("lessons", "# LESSONS\n\n" + _bullet("Curl beats the browser.", "curl") + "\n")
    w.write("index", "# INDEX\n\n- agent_output/ — reports\n")
    return w


def _path(wf, key):
    return wf._file_path(key)


# ---------------------------------------------------------------------------
# b. archive on removal (the write path, for the Memory session's writes)
# ---------------------------------------------------------------------------

def test_a_memory_run_removing_an_entry_archives_it(wf):
    new = wf.read("decisions").replace(
        _bullet("PenguinHarness → watchlist", "penguin") + "\n", "")
    token = M.bind_writer(memory_session=True)
    try:
        merged, warnings = M.process_on_write(wf.workspace, _path(wf, "decisions"), new, today=TODAY)
    finally:
        M.unbind_writer(token)
    assert "id:penguin" not in merged
    archive = wf.read("decisions_archive")
    assert f"## [archived {TODAY}]" in archive
    assert _bullet("PenguinHarness → watchlist", "penguin") in archive
    assert any("moved to DECISIONS_ARCHIVE.md" in w for w in warnings)
    assert not any("put back" in w for w in warnings)


def test_a_memory_run_removing_a_pinned_entry_gets_it_back(wf):
    new = wf.read("decisions").replace(_bullet("Pinned rule", "pinrule", tag="pinned") + "\n", "")
    token = M.bind_writer(memory_session=True)
    try:
        merged, warnings = M.process_on_write(wf.workspace, _path(wf, "decisions"), new, today=TODAY)
    finally:
        M.unbind_writer(token)
    assert "id:pinrule" in merged
    assert wf.read("decisions_archive") is None


def test_a_working_agents_removal_is_still_put_back(wf):
    """Outside the Memory session nothing changes: strict conservation."""
    new = wf.read("decisions").replace(_bullet("PenguinHarness → watchlist", "penguin") + "\n", "")
    merged, warnings = M.process_on_write(wf.workspace, _path(wf, "decisions"), new, today=TODAY)
    assert "id:penguin" in merged
    assert wf.read("decisions_archive") is None


def test_a_merge_with_supersedes_lines_keeps_working(wf):
    old = wf.read("decisions")
    merged_entry = ("- Pricing is per seat, never per project.\n"
                    "  supersedes: Old pricing: per seat\n"
                    "  supersedes: Older pricing: per project\n")
    new = old.replace(_bullet("Old pricing: per seat", "price1") + "\n", "") \
             .replace(_bullet("Older pricing: per project", "price0") + "\n", "") + merged_entry
    token = M.bind_writer(memory_session=True)
    try:
        merged, _ = M.process_on_write(wf.workspace, _path(wf, "decisions"), new, today=TODAY)
    finally:
        M.unbind_writer(token)
    archive = wf.read("decisions_archive")
    assert "## [replaced 2026-11-30 by id:" in archive
    assert "id:price1" in archive and "id:price0" in archive
    assert f"## [archived {TODAY}]" not in archive      # the link, not a bare removal
    assert "Pricing is per seat, never per project." in merged
    assert "supersedes:" not in M.strip_format_header(merged)


@pytest.mark.asyncio
async def test_the_postpass_archives_what_the_run_dropped_outside_the_write_path(wf):
    async def deleter(task_text):
        text = wf.read("decisions")
        with open(_path(wf, "decisions"), "w", encoding="utf-8") as f:   # bypasses the write path
            f.write(text.replace(_bullet("TabTin → watchlist", "tabtin") + "\n  **Chose:** A.\n", "")
                        .replace(_bullet("Pinned rule", "pinrule", tag="pinned") + "\n", ""))
        return E.TurnResult(mode="disk", llm_calls=1, tool_calls=1)
    r = await E.run_pass(wf, deleter, today=TODAY, over_keys=["decisions"])
    assert r.ok and r.outcome == "restored"           # the pinned one came back
    assert "tabtin" in r.archived and r.restored == ["pinrule"]
    archive = wf.read("decisions_archive")
    assert _bullet("TabTin → watchlist", "tabtin") + "\n  **Chose:** A." in archive
    live = wf.read("decisions")
    assert "id:tabtin" not in live and "id:pinrule" in live


def test_the_task_message_says_edit_the_live_file_and_the_daemon_archives():
    sizes = {"state": (1, 1, 1), "decisions": (8000, 7000, 6000),
             "lessons": (10, 5000, 4000), "index": (10, 1500, 900)}
    text = E.build_task_message(sizes=sizes, folded=[], over=["decisions"], forced=False,
                                pointer_paths=[], last_pass=None, sessions=[], today=TODAY,
                                tool_cap=12)
    flat = " ".join(text.split())
    assert "PROJECT_STATE" not in text                   # kept at budget by rule
    assert "- DECISIONS.md: 8,000 tokens (soft 7,000, target 6,000) — OVER" in text
    assert "the daemon moves it, intact, to DECISIONS_ARCHIVE.md" in flat or \
        "the daemon moves it, intact, to the file's archive" in flat
    assert "supersedes:" in flat
    assert "Write the archive first" not in flat          # the agent no longer copies
    assert "## [archived" not in text
    assert "Never touch entries tagged tag:pinned." in flat


# ---------------------------------------------------------------------------
# c. back-off after a run that changed nothing
# ---------------------------------------------------------------------------

def _over(wf, extra=0):
    big = "\n".join(_bullet(f"recent item {i} " + "r" * 400, f"big{i:03d}", "2026-09-18")
                    for i in range(80 + extra))
    wf.write("decisions", DECISIONS + "\n" + big + "\n")


def test_no_rerun_after_a_no_change_run_until_the_file_grew_ten_percent(wf):
    _over(wf)
    long_ago = datetime.now(timezone.utc) - timedelta(hours=4)
    E.write_marker(wf.dir, editor_ran_at=long_ago, outcome="no_change")
    size = os.stat(_path(wf, "decisions")).st_size
    # changed, old enough, but grown by under 10%
    _over(wf, extra=2)
    assert os.stat(_path(wf, "decisions")).st_size < size * 1.1
    assert E.auto_run_due(wf.dir, over_keys=["decisions"]) is False
    # grown past 10%
    _over(wf, extra=12)
    assert os.stat(_path(wf, "decisions")).st_size >= size * 1.1
    assert E.auto_run_due(wf.dir, over_keys=["decisions"]) is True


def test_an_edited_run_does_not_back_off(wf):
    _over(wf)
    E.write_marker(wf.dir, editor_ran_at=datetime.now(timezone.utc) - timedelta(hours=4),
                   outcome="edited")
    _over(wf, extra=1)
    assert E.auto_run_due(wf.dir, over_keys=["decisions"]) is True


def test_the_floor_and_the_delta_gate_still_hold(wf):
    _over(wf)
    E.write_marker(wf.dir, editor_ran_at=datetime.now(timezone.utc) - timedelta(minutes=5),
                   outcome="edited")
    _over(wf, extra=40)
    assert E.auto_run_due(wf.dir, over_keys=["decisions"]) is False      # the interval
    E.write_marker(wf.dir, editor_ran_at=datetime.now(timezone.utc) - timedelta(hours=4),
                   outcome="edited")
    assert E.auto_run_due(wf.dir, over_keys=["decisions"]) is False      # no delta


@pytest.mark.asyncio
async def test_the_routine_records_the_outcome_and_backs_off(wf):
    _over(wf)
    calls = []

    async def quiet(task_text):
        calls.append(task_text)
        return E.TurnResult(mode="disk", llm_calls=1)
    assert await run_session_end_routine(None, None, wf, session_uuid="s", bypass_idempotency=True,
                                         run_turn=quiet) == "no_change"
    assert E.read_marker(wf.dir)["editor_last_outcome"] == "no_change"
    # a small growth is a delta, but not enough for another model run
    _over(wf, extra=2)
    assert await run_session_end_routine(None, None, wf, session_uuid="s", bypass_idempotency=True,
                                         run_turn=quiet) == "no_delta"
    assert len(calls) == 1
    # an explicit checkpoint_state is not bound by the back-off
    assert await run_session_end_routine(None, None, wf, session_uuid="s", bypass_idempotency=True,
                                         run_turn=quiet, force=True) == "no_change"
    assert len(calls) == 2


# -- a failed run is a failed run, not "nothing to change" ------------------

async def _tidy(wf, run_turn):
    return await run_session_end_routine(None, None, wf, session_uuid="s", bypass_idempotency=True,
                                         run_turn=run_turn)


def _age_marker(wf, **ago):
    """Every time in the marker moves into the past by ``ago``."""
    data = E.read_marker(wf.dir)
    for key in (E.WATERMARK_KEY, E.FAILED_AT_KEY):
        if key in data:
            data[key] = (datetime.fromisoformat(data[key]) - timedelta(**ago)).isoformat()
    with open(E._marker_path(wf.dir), "w", encoding="utf-8") as f:
        json.dump(data, f)


@pytest.mark.asyncio
@pytest.mark.parametrize("ended", ["llm_error", "budget_blocked", "context_overflow", "cancel", "not_started"])
async def test_a_run_the_model_did_not_finish_is_failed_and_retried_after_an_hour(wf, ended):
    assert E.EDITOR_RETRY_AFTER_FAILURE_S == 60 * 60
    # the run before it changed nothing: that wait must not hold the retry
    _over(wf)
    E.write_marker(wf.dir, editor_ran_at=datetime.now(timezone.utc) - timedelta(days=1), outcome="no_change")
    _over(wf, extra=12)
    calls = []

    async def refused(task_text):
        calls.append(task_text)
        return E.TurnResult(mode="disk", llm_calls=1, ended=ended)

    result = await E.run_pass(wf, refused, over_keys=["decisions"])
    assert not result.ok and result.outcome == "failed" and ended in result.error
    calls.clear()

    _over(wf, extra=12)
    assert await _tidy(wf, refused) == "backstop_only"
    stored = E.read_marker(wf.dir)
    assert stored[E.OUTCOME_KEY] == "failed" and stored[E.FAILED_AT_KEY]
    _over(wf, extra=13)                                  # hardly grown since
    assert await _tidy(wf, refused) == "too_soon"
    assert E.auto_run_due(wf.dir, over_keys=["decisions"]) is False
    assert len(calls) == 1
    _age_marker(wf, minutes=61)
    _over(wf, extra=13)
    assert E.auto_run_due(wf.dir, over_keys=["decisions"]) is True
    assert await _tidy(wf, refused) == "backstop_only"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_a_run_cut_off_by_the_time_limit_is_failed_even_when_the_loop_swallows_it(wf, monkeypatch):
    import asyncio
    monkeypatch.setattr(E, "EDITOR_TOTAL_TIMEOUT_S", 0.05)
    _over(wf)

    async def hangs(task_text):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            pass                                         # what the agent loop does
        return E.TurnResult(mode="disk", llm_calls=3, ended="cancel")

    result = await E.run_pass(wf, hangs, over_keys=["decisions"])
    assert not result.ok and result.error == "turn timed out"
    assert await _tidy(wf, hangs) == "backstop_only"
    assert E.FAILED_AT_KEY in E.read_marker(wf.dir)


@pytest.mark.asyncio
async def test_a_run_that_works_clears_the_failure(wf):
    _over(wf)
    E.record_failure(wf.dir, failed_at=datetime.now(timezone.utc) - timedelta(hours=2))
    assert E.has_delta(wf.dir) and E.watermark(wf.dir) is None     # no pass has finished

    async def quiet(task_text):
        return E.TurnResult(mode="disk", llm_calls=1, ended="text_complete")
    assert await _tidy(wf, quiet) == "no_change"
    assert E.FAILED_AT_KEY not in E.read_marker(wf.dir)
    assert E.read_marker(wf.dir)[E.OUTCOME_KEY] == "no_change"


def test_the_marker_keeps_its_old_keys_for_an_older_daemon(wf):
    E.write_marker(wf.dir, editor_ran_at=datetime.now(timezone.utc), outcome="no_change")
    data = E.read_marker(wf.dir)
    for key in ("state", "decisions", "lessons", "index", E.WATERMARK_KEY):
        assert key in data
    # a later marker write without a run keeps the outcome
    E.write_marker(wf.dir, editor_ran_at=None)
    assert E.read_marker(wf.dir)["editor_last_outcome"] == "no_change"


# ---------------------------------------------------------------------------
# a. fresh context per run
# ---------------------------------------------------------------------------

class _PB:
    def build(self, context):
        return ("cached-system-prefix", "semi-stable-suffix", "dynamic-runtime")


_USAGE = TokenUsage(input_tokens=100, output_tokens=7, cache_read_tokens=80)


def _reply(text):
    return [StreamChunk(text=text), StreamChunk(is_final=True, usage=_USAGE, finish_reason="stop")]


def _call(call_id, name, args):
    return [StreamChunk(tool_calls_delta=[{"index": 0, "id": call_id, "type": "function",
                                           "function": {"name": name, "arguments": json.dumps(args)}}]),
            StreamChunk(is_final=True, usage=_USAGE, finish_reason="tool_calls")]


class _LLM:
    provider, model, sdk = "test", "test-model", "openai"

    def __init__(self, script):
        self.script, self.sent = script, []

    async def stream(self, messages, tools=None):
        self.sent.append([dict(m) for m in messages])
        for chunk in self.script[min(len(self.sent) - 1, len(self.script) - 1)]:
            yield chunk

    async def complete(self, messages, tools=None):
        return LLMResponse(raw_message={"role": "assistant", "content": "x"}, text="x",
                           tool_calls=[], usage=_USAGE)


class _Tools:
    def schemas(self):
        return [{"type": "function", "function": {"name": "read", "description": "read",
                 "parameters": {"type": "object", "properties": {}}}}]

    def tool_names(self):
        return ["read"]

    def is_async(self, name):
        return False

    def reset_run_state(self):
        pass

    def execute(self, name, arguments):
        return ToolResult(content="RESULT-OF-" + arguments.get("path", ""))


def _text(messages):
    return "\n".join(str(m.get("content")) for m in messages)


@pytest.mark.asyncio
async def test_each_memory_run_sends_only_its_own_rows(tmp_path):
    ws = str(tmp_path)
    WorkspaceFileManager(ws).write("decisions", DECISIONS)
    session = Session.new("demo_mem00001", ws, origin="memory")
    ctx = PromptContext(workspace=ws, model="test-model", autonomy=Autonomy.HANDS_OFF,
                        enabled_agents=[], tool_names=["read"], os_type="linux",
                        datetime_now="2026-01-01T00:00:00", context_usage_pct=0.0)
    cm = ContextManager(session, _PB(), ctx, model_context_limit=200_000)
    llm = _LLM([_call("c1", "read", {"path": "RUN-ONE-READ"}), _reply("RUN-ONE-DONE")])
    loop = AgentLoop(session, llm, _Tools(), cm, project_dir=ws, max_iterations=10,
                     memory_record_enabled=False)

    session.append({"role": "user", "content": "TASK-ONE", "source": "daemon",
                    "_meta": {"event": "memory_task", "trigger": "over_budget"}})
    await loop.run()
    run_one_calls = len(llm.sent)
    assert run_one_calls == 2
    assert "RESULT-OF-RUN-ONE-READ" in _text(llm.sent[-1])     # within a run: all its rows

    llm.script = [_call("c2", "read", {"path": "RUN-TWO-READ"}), _reply("RUN-TWO-DONE")]
    llm.sent.clear()
    session.append({"role": "user", "content": "TASK-TWO", "source": "daemon",
                    "_meta": {"event": "memory_task", "trigger": "over_budget"}})
    await loop.run()
    assert len(llm.sent) == 2
    for sent in llm.sent:
        text = _text(sent)
        assert "TASK-TWO" in text
        for old in ("TASK-ONE", "RUN-ONE-READ", "RUN-ONE-DONE"):
            assert old not in text, old
        # the shared prefix is still there
        assert sent[0]["content"] == "cached-system-prefix"
        assert any("[DECISIONS.md" in str(m.get("content")) for m in sent)
    assert "RESULT-OF-RUN-TWO-READ" in _text(llm.sent[-1])
    # run one's rows are still in the transcript on disk
    assert "TASK-ONE" in _text(session.get_messages())


def test_a_chat_session_keeps_its_history(tmp_path):
    ws = str(tmp_path)
    session = Session.new("demo_chat0001", ws)
    session.append({"role": "user", "content": "EARLIER", "source": "user"})
    session.append({"role": "assistant", "content": "ok", "source": "management"})
    session.append({"role": "user", "content": "NOW", "source": "daemon",
                    "_meta": {"event": "memory_task"}})
    ctx = PromptContext(workspace=ws, model="m", autonomy=Autonomy.HANDS_OFF,
                        enabled_agents=[], tool_names=[], os_type="linux",
                        datetime_now="2026-01-01T00:00:00", context_usage_pct=0.0)
    cm = ContextManager(session, _PB(), ctx, model_context_limit=200_000)
    assert "EARLIER" in _text(cm.prepare())
