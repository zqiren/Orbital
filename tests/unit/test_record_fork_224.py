# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 224 Part A: a pinned Claude Code / Codex agent's end-of-turn record
runs on a throwaway fork of its session, never on the session itself.

Covered here: the boundary line (which turns a record covers, on both send
paths), the record store (persisted marker, fallback flag, fork ledger and
the start sweep), the write guard, each transport's fork (Claude: pinned id,
cut, PreToolUse confinement, usage under the parent's id; Codex: ephemeral
``thread/fork`` cut at ``lastTurnId``, Orbital answering its asks), the
manager's fork path and its fallback, the record-fork dispatch token, and
the pinned standing instruction.
"""

from __future__ import annotations

import asyncio
import json
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_os.agent.loop import MEMORY_RECORD_KIND, build_worker_memory_record_text
from agent_os.agent.session import Session, persist_user_row
from agent_os.daemon_v2 import record_fork
from agent_os.daemon_v2.agent_manager import AgentManager, ProjectHandle
from agent_os.daemon_v2.models import make_session_key

PROJECT = "proj_fork"
SID = "sess-fork-0001"
HANDLE = "claude-code"


@pytest.fixture(autouse=True)
def _by_tools(monkeypatch):
    """These tests are about the fork itself, with the agent editing the
    files; the record written in the reply is ``test_record_reply_1224.py``."""
    monkeypatch.setattr(record_fork, "RECORD_VIA", record_fork.RECORD_BY_TOOLS)


# ---------------------------------------------------------------------------
# The boundary line in the record text
# ---------------------------------------------------------------------------


def test_no_boundary_leaves_the_worker_text_byte_identical():
    assert (build_worker_memory_record_text(["a.py"], boundary=None)
            == build_worker_memory_record_text(["a.py"]))


def test_the_boundary_sits_after_the_files_line_and_before_the_rules():
    line = 'This turn began with the user\'s message that starts: "fix it". Everything before it is already recorded.'
    text = build_worker_memory_record_text(["a.py"], boundary=line)
    head = ("[Orbital memory] Your last turn is ending. Decide whether anything durable\n"
            "happened in it. Files this turn changed: a.py\n" + line + "\n"
            "If so, update orbital/PROJECT_STATE.md")
    assert text.startswith(head)
    # Only the line was added.
    assert text.replace(line + "\n", "", 1) == build_worker_memory_record_text(["a.py"])


def test_a_worktree_rewrite_never_touches_the_quoted_user_words():
    line = 'This turn began with the user\'s message that starts: "read orbital/notes". Everything before it is already recorded.'
    text = build_worker_memory_record_text([], memory_dir="/p/orbital", boundary=line)
    assert line in text
    assert "update /p/orbital/PROJECT_STATE.md" in text


# ---------------------------------------------------------------------------
# Which turns a record covers
# ---------------------------------------------------------------------------


def _marker(dispatch_id, text, *, record=False, handle=HANDLE, ts=None):
    row = {"role": "system", "source": "daemon",
           "content": f'[Sub-agent] Message sent to {handle}: "{text}". Transcript: t.jsonl',
           "timestamp": ts or f"2026-12-17T10:00:{len(dispatch_id):02d}+00:00",
           "_meta": {"dispatch_id": dispatch_id, "handle": handle, "initiator": "user_pinned"}}
    if record:
        row["_kind"] = MEMORY_RECORD_KIND
    return row


def test_a_single_unrecorded_turn_is_named_as_this_turn():
    rows = [_marker("d1", "first thing"), _marker("d2", "second\nthing   here")]
    span = record_fork.record_span(rows, HANDLE, recorded_through="d1")
    assert (span.first_dispatch_id, span.through, span.turns) == ("d2", "d2", 1)
    assert record_fork.boundary_line(span) == (
        'This turn began with the user\'s message that starts: "second thing here". '
        "Everything before it is already recorded.")


def test_missed_records_name_the_first_unrecorded_turn():
    rows = [_marker("d1", "one"), _marker("d2", "two"), _marker("d3", "three")]
    span = record_fork.record_span(rows, HANDLE, recorded_through="d1")
    assert (span.first_dispatch_id, span.through, span.turns) == ("d2", "d3", 2)
    line = record_fork.boundary_line(span)
    assert line.startswith('The turns since the user\'s message that starts: "two" are not recorded yet')
    assert "Everything before that message is already recorded." in line


def test_an_in_session_record_turn_is_an_anchor_too_and_the_later_one_wins():
    rows = [_marker("d1", "one"), _marker("r1", "[Orbital memory] …", record=True),
            _marker("d2", "two")]
    span = record_fork.record_span(rows, HANDLE, recorded_through=None)
    assert span.first_dispatch_id == "d2" and span.turns == 1
    # A fork's marker after the in-session record moves the anchor further.
    rows.append(_marker("d3", "three"))
    span = record_fork.record_span(rows, HANDLE, recorded_through="d2")
    assert span.first_dispatch_id == "d3"


def test_no_anchor_means_every_turn_of_the_session_is_unrecorded():
    rows = [_marker("d1", "one"), _marker("d2", "two")]
    span = record_fork.record_span(rows, HANDLE, recorded_through=None)
    assert span.first_dispatch_id == "d1" and span.turns == 2


def test_the_span_stops_at_the_turn_the_record_was_scheduled_for():
    rows = [_marker("d1", "one"), _marker("d2", "two"), _marker("d3", "three")]
    span = record_fork.record_span(rows, HANDLE, recorded_through="d1", through="d2")
    assert (span.through, span.turns) == ("d2", 1)
    # Already recorded through d2: nothing left up to d2.
    assert record_fork.record_span(rows, HANDLE, recorded_through="d3", through="d2") is None


def test_other_workers_markers_are_not_this_workers_turns_and_the_preview_is_cut():
    long = "x" * 200
    rows = [_marker("c1", "codex work", handle="codex"), _marker("d1", long)]
    span = record_fork.record_span(rows, HANDLE, recorded_through=None)
    assert span.first_dispatch_id == "d1"
    assert span.first_preview == "x" * record_fork.PREVIEW_CHARS + "…"
    assert record_fork.last_turn_dispatch(rows, HANDLE) == "d1"


def test_no_turns_no_line():
    assert record_fork.record_span([], HANDLE, None) is None
    assert record_fork.boundary_line(None) is None


# ---------------------------------------------------------------------------
# The store: marker, fallback, fork ledger, sweep
# ---------------------------------------------------------------------------


def test_the_store_survives_a_restart_and_keeps_keys_it_does_not_know(tmp_path):
    path = tmp_path / record_fork.FILE_NAME
    path.write_text(json.dumps({"future": {"x": 1}}), encoding="utf-8")
    key = record_fork.session_key(PROJECT, SID, HANDLE)
    s1 = record_fork.RecordStore(str(tmp_path))
    s1.set_recorded(key, "d7")
    s1.set_fork_off(key, "boom")
    s2 = record_fork.RecordStore(str(tmp_path))
    assert s2.session_state(key)["recorded_through"] == "d7"
    assert s2.fork_off(key) is True
    assert json.loads(path.read_text(encoding="utf-8"))["future"] == {"x": 1}


def test_a_broken_store_file_reads_empty_and_is_replaced(tmp_path):
    (tmp_path / record_fork.FILE_NAME).write_text("{not json", encoding="utf-8")
    store = record_fork.RecordStore(str(tmp_path))
    assert store.forks() == {} and store.session_state("k") == {}
    store.set_recorded("k", "d1")
    assert store.session_state("k")["recorded_through"] == "d1"


def test_the_sweep_deletes_listed_forks_and_nothing_else(tmp_path):
    projects = tmp_path / "claude" / "projects" / "-ws"
    projects.mkdir(parents=True)
    fork_file = projects / "f-1111.jsonl"
    fork_file.write_text("{}\n", encoding="utf-8")
    (projects / "f-1111").mkdir()                       # sibling subagent folder
    other = projects / "users-own.jsonl"
    other.write_text("{}\n", encoding="utf-8")
    store = record_fork.RecordStore(str(tmp_path))
    store.add_fork("a", {"agent": "claude-code", "native_id": "f-1111", "path": str(fork_file)})
    store.add_fork("b", {"agent": "codex", "native_id": "T9"})          # ephemeral: no file
    store.add_fork("c", {"agent": "claude-code", "native_id": "zzz",     # path not its id
                         "path": str(other)})
    removed = store.sweep()
    assert sorted(removed) == ["a", "b"]
    assert not fork_file.exists() and not (projects / "f-1111").exists()
    assert other.exists()                               # never a file the entry does not name
    assert list(store.forks()) == ["c"]


def test_a_fork_file_under_another_project_folder_is_found_by_its_id(tmp_path):
    projects = tmp_path / "projects"
    (projects / "-real-slug").mkdir(parents=True)
    real = projects / "-real-slug" / "f-2222.jsonl"
    real.write_text("{}\n", encoding="utf-8")
    record_fork.delete_fork_files({"agent": "claude-code", "native_id": "f-2222",
                                   "path": str(projects / "-our-slug" / "f-2222.jsonl")})
    assert not real.exists()


# ---------------------------------------------------------------------------
# What a fork may write
# ---------------------------------------------------------------------------


def test_the_guard_allows_the_memory_files_and_nothing_else(tmp_path):
    ws = str(tmp_path)
    allow = record_fork.memory_write_guard(ws, HANDLE)
    for rel in ("orbital/PROJECT_STATE.md", "orbital/DECISIONS.md", "orbital/LESSONS.md",
                "orbital/INDEX.md", "orbital/ASKS.md", "orbital/instructions/project_goals.md",
                f"orbital/sub_agents/{HANDLE}/MEMORY.md"):
        assert allow(rel), rel
        assert allow(os.path.join(ws, rel)), rel
    for rel in ("notes.txt", "orbital/instructions/user_directives.md",
                "orbital/sub_agents/codex/MEMORY.md", "orbital/history/versions.jsonl",
                "orbital/../PROJECT_STATE.md", "", None):
        assert not allow(rel), rel


def test_in_a_worktree_only_the_project_folders_memory_counts(tmp_path):
    ws, wt = tmp_path / "proj", tmp_path / "wt"
    ws.mkdir()
    wt.mkdir()
    allow = record_fork.memory_write_guard(str(ws), HANDLE, cwd=str(wt))
    assert allow(str(ws / "orbital" / "PROJECT_STATE.md"))
    assert not allow("orbital/PROJECT_STATE.md")        # the worktree's copy


def test_a_symlinked_workspace_resolves_on_both_sides(tmp_path):
    real = tmp_path / "real"
    (real / "orbital").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real)
    allow = record_fork.memory_write_guard(str(link), HANDLE)
    assert allow(str(real / "orbital" / "PROJECT_STATE.md"))
    assert allow(str(link / "orbital" / "PROJECT_STATE.md"))


# ---------------------------------------------------------------------------
# Claude Code: the fork transport
# ---------------------------------------------------------------------------

sdk = pytest.importorskip("agent_os.agent.transports.sdk_transport")


def _claude_parent(tmp_path, **kw):
    t = sdk.SDKTransport(system_prompt="APPEND", model="opus", effort="high",
                         dispatch_mcp={"url": "http://127.0.0.1:1/mcp", "token": "parent"},
                         orbital_dir=str(tmp_path / "orbital"), **kw)
    t._session_id = "parent-sid"
    t.permission_mode = "auto"
    t.quota_key = "claude-code@acct"
    t.start_spec = ("claude", ["--verbose"], str(tmp_path), {"CLAUDE_CONFIG_DIR": str(tmp_path / "cfg")})
    t._workspace = str(tmp_path)
    return t


def test_a_claude_turn_end_is_the_cut_point():
    from claude_agent_sdk.types import AssistantMessage, TextBlock
    t = sdk.SDKTransport()
    t._message_to_events(AssistantMessage(content=[TextBlock(text="hi")], model="m",
                                          parent_tool_use_id=None, uuid="u-1"))
    # One of Claude Code's own sub-agents: not the worker's thread.
    t._message_to_events(AssistantMessage(content=[TextBlock(text="sub")], model="m",
                                          parent_tool_use_id="toolu_x", uuid="u-sub"))
    assert t.record_cut is None                      # not until the turn ends
    t._emit_turn_complete(origin="dispatch", cause="success")
    assert t.record_cut == "u-1"


def test_a_claude_record_fork_mirrors_the_parent_and_pins_its_own_id(tmp_path):
    parent = _claude_parent(tmp_path)
    parent.record_cut = "u-9"
    assert parent.can_fork_record is True
    allow = lambda p: True  # noqa: E731
    fork = parent.record_fork(fork_id="f-1", allow_write=allow,
                              dispatch_mcp={"url": "http://127.0.0.1:1/mcp", "token": "fork"})
    assert fork.can_fork_record is False               # a fork is never forked again
    assert fork._resume_session_id == "parent-sid" and fork._fork_session is True
    assert fork._resume_session_at == "u-9"
    assert (fork._system_prompt, fork._model, fork._effort) == ("APPEND", "opus", "high")
    assert fork._mode_pick == "auto" and fork.quota_key == "claude-code@acct"
    assert fork.dispatch_mcp["token"] == "fork"
    entry = fork.record_fork_entry()
    assert entry["path"] == os.path.join(str(tmp_path / "cfg"), "projects",
                                         sdk.SDKTransport.claude_project_slug(str(tmp_path)),
                                         "f-1.jsonl")
    # A cut taken when the record was scheduled wins over a later turn end.
    parent.record_cut = "u-10"
    assert parent.record_fork(fork_id="f-2", allow_write=allow, cut="u-9")._resume_session_at == "u-9"


def test_no_finished_turn_no_fork(tmp_path):
    parent = _claude_parent(tmp_path)
    with pytest.raises(RuntimeError):
        parent.record_fork(fork_id="f", allow_write=lambda p: True)


@pytest.mark.asyncio
async def test_a_claude_fork_starts_with_its_id_the_cut_and_the_confining_hook(tmp_path):
    parent = _claude_parent(tmp_path)
    parent.record_cut = "u-9"
    fork = parent.record_fork(fork_id="f-1", allow_write=lambda p: False)
    with patch.object(sdk, "ClaudeSDKClient") as MockClient:
        MockClient.return_value.connect = AsyncMock()
        await fork.start("claude", [], str(tmp_path), {})
        opts = MockClient.call_args.kwargs["options"]
    assert opts.session_id == "f-1" and opts.resume == "parent-sid"
    assert opts.fork_session is True and opts.resume_session_at == "u-9"
    assert opts.system_prompt["append"] == "APPEND"
    assert list(opts.mcp_servers) == ["orbital"]       # same servers: same tools
    [matcher] = opts.hooks["PreToolUse"]
    assert matcher.matcher is None and matcher.hooks == [fork._record_fork_hook]
    await fork.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool, tool_input, decision", [
    ("Read", {"file_path": "/anything"}, "allow"),
    ("Grep", {"pattern": "x"}, "allow"),
    ("Edit", {"file_path": "MEM"}, "allow"),
    ("Write", {"file_path": "notes.txt"}, "deny"),
    ("MultiEdit", {"file_path": "src/a.py"}, "deny"),
    ("Bash", {"command": "echo hi > x"}, "deny"),
    ("mcp__orbital__dispatch", {"agent": "codex"}, "deny"),
    ("Agent", {"prompt": "go"}, "deny"),
    ("AskUserQuestion", {}, "deny"),
])
async def test_the_claude_fork_hook_allows_reads_and_memory_writes_only(tmp_path, tool, tool_input, decision):
    parent = _claude_parent(tmp_path)
    parent.record_cut = "u-1"
    fork = parent.record_fork(fork_id="f", allow_write=lambda p: p == "MEM")
    out = await fork._record_fork_hook({"tool_name": tool, "tool_input": tool_input}, "id", None)
    assert out["hookSpecificOutput"]["permissionDecision"] == decision


def test_the_claude_forks_usage_is_the_parent_sessions(tmp_path):
    from claude_agent_sdk.types import ResultMessage
    parent = _claude_parent(tmp_path)
    parent.record_cut = "u-1"
    fork = parent.record_fork(fork_id="f-1", allow_write=lambda p: True)
    fork._session_id = "f-1"
    fork._workspace = str(tmp_path)
    events = []
    with patch("agent_os.budget.ledger.append_event", side_effect=lambda ws, ev: events.append(ev)):
        fork._capture_usage(ResultMessage(
            subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=1,
            session_id="f-1", total_cost_usd=0.02,
            usage={"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 100}))
    [event] = events
    # The fork reports its own cost from zero (probe 2026-12-17): all of it counts once.
    assert event.session_id == "parent-sid" and event.reported_cost == pytest.approx(0.02)


# ---------------------------------------------------------------------------
# Codex: the fork transport
# ---------------------------------------------------------------------------

from agent_os.agent.transports.codex_transport import CodexTransport  # noqa: E402


class _Stdin:
    def __init__(self):
        self.frames: list[dict] = []

    def write(self, data: bytes) -> None:
        self.frames.append(json.loads(data.decode("utf-8")))

    async def drain(self) -> None:
        pass

    def close(self) -> None:
        pass


def _codex_parent():
    t = CodexTransport(dispatch_url="http://127.0.0.1:1/mcp")
    t._thread_id = "T1"
    t._effective_model = "gpt-6-sol"
    t._effort = "low"
    t.start_spec = ("codex", [], "/ws", {"ORBITAL_DISPATCH_TOKEN": "parent"})
    return t


def _wire(t):
    stdin = _Stdin()

    class _P:
        pid = 1
        returncode = None

        def kill(self):
            pass
    p = _P()
    p.stdin = stdin
    t._popen = p
    t._alive = True
    return stdin


@pytest.mark.asyncio
async def test_a_codex_turn_end_is_the_cut_point():
    t = _codex_parent()
    await t._on_turn_completed({"turn": {"id": "U5", "status": "completed"}})
    assert t.record_cut == "U5" and t.last_turn_cause == "success"
    await t._on_turn_completed({"turn": {"id": "U6", "status": "failed"}})
    assert t.record_cut == "U5"                      # a failed turn is not a cut point


def test_the_codex_fork_opens_an_ephemeral_read_only_fork_at_the_cut():
    parent = _codex_parent()
    parent.record_cut = "U5"
    assert parent.can_fork_record is True
    fork = parent.record_fork(fork_id="k", allow_write=lambda p: True)
    assert fork.can_fork_record is False
    fork._orbital_env = {}
    method, params = fork._thread_open_request("/ws")
    assert method == "thread/fork"
    assert params == {"threadId": "T1", "lastTurnId": "U5", "cwd": "/ws", "ephemeral": True,
                      "excludeTurns": True, "approvalPolicy": "on-request",
                      "sandbox": "read-only", "model": "gpt-6-sol"}
    # Same argv as the parent: tools and MCP servers unchanged.
    assert fork._dispatch_argv() == parent._dispatch_argv()
    assert fork._effort == "low"


@pytest.mark.asyncio
async def test_codex_fork_asks_are_answered_by_orbital_memory_yes_else_no():
    parent = _codex_parent()
    parent.record_cut = "U5"
    fork = parent.record_fork(fork_id="k", allow_write=lambda p: p.endswith("orbital/PROJECT_STATE.md"))
    stdin = _wire(fork)
    await fork._on_item("item/started", {"type": "fileChange", "id": "fc1", "changes": [
        {"path": "/ws/orbital/PROJECT_STATE.md", "kind": {"type": "update", "move_path": None}}]})
    await fork._on_item("item/started", {"type": "fileChange", "id": "fc2", "changes": [
        {"path": "/ws/orbital/PROJECT_STATE.md", "kind": {"type": "update"}},
        {"path": "/ws/notes.txt", "kind": {"type": "add"}}]})
    await fork._on_item("item/started", {"type": "fileChange", "id": "fc3", "changes": [
        {"path": "/ws/orbital/PROJECT_STATE.md", "kind": {"type": "delete"}}]})
    for rpc, item in ((1, "fc1"), (2, "fc2"), (3, "fc3")):
        await fork._route_server_message({"jsonrpc": "2.0", "id": rpc,
                                          "method": "item/fileChange/requestApproval",
                                          "params": {"itemId": item}})
    await fork._route_server_message({"jsonrpc": "2.0", "id": 4,
                                      "method": "item/commandExecution/requestApproval",
                                      "params": {"itemId": "c1", "command": "rm -rf x"}})
    await fork._route_server_message({"jsonrpc": "2.0", "id": 5,
                                      "method": "item/tool/requestUserInput", "params": {}})
    answers = {f["id"]: f.get("result", {}).get("decision", "error" if "error" in f else None)
               for f in stdin.frames}
    assert answers == {1: "accept", 2: "decline", 3: "decline", 4: "decline", 5: "error"}
    # Nothing reached the user.
    events = [fork._event_queue.get_nowait() for _ in range(fork._event_queue.qsize())]
    assert fork._pending_approvals == {}
    assert {e.event_type for e in events} == {"tool_use"}   # no permission card, no question


@pytest.mark.asyncio
async def test_the_codex_forks_usage_is_the_parent_threads():
    parent = _codex_parent()
    parent.record_cut = "U5"
    fork = parent.record_fork(fork_id="k", allow_write=lambda p: True)
    fork._thread_id = "FORK"
    fork._workspace = "/ws"
    fork._track_token_usage({"threadId": "FORK", "turnId": "V1", "tokenUsage": {
        "last": {"inputTokens": 30, "cachedInputTokens": 20, "outputTokens": 3, "totalTokens": 33},
        # The fork's ``total`` carries the parent's running total (probe): unused.
        "total": {"totalTokens": 99999}}})
    events = []
    with patch("agent_os.budget.ledger.append_event", side_effect=lambda ws, ev: events.append(ev)):
        fork._emit_token_usage("V1")
    [event] = events
    assert event.session_id == "T1"


@pytest.mark.asyncio
async def test_a_codex_fork_codex_wrote_to_disk_is_deleted_before_its_server_stops(monkeypatch):
    parent = _codex_parent()
    parent.record_cut = "U5"
    fork = parent.record_fork(fork_id="k", allow_write=lambda p: True)
    stdin = _wire(fork)
    fork._thread_id = "FORK"
    fork._rollout_path = "/codex/rollout-FORK.jsonl"
    assert fork.record_fork_entry() == {"agent": "codex", "native_id": "FORK",
                                        "path": "/codex/rollout-FORK.jsonl"}
    calls = []

    async def fake_request(method, params=None, timeout=None):
        calls.append(method)
        return {}
    monkeypatch.setattr(fork, "_request", fake_request)
    await fork.stop()
    assert calls[:2] == ["thread/delete", "thread/unsubscribe"]
    fork._rollout_path = None
    assert "path" not in fork.record_fork_entry()


# ---------------------------------------------------------------------------
# run_fork: ledger before use, delete after, never raises
# ---------------------------------------------------------------------------


class _FakeFork:
    def __init__(self, path, *, cause="success", fail_start=False):
        self.path, self.cause, self.fail_start = path, cause, fail_start
        self.started = self.stopped = False
        self.sent = None

    def record_fork_entry(self):
        return {"agent": "claude-code", "native_id": os.path.basename(self.path)[:-6],
                "path": self.path}

    async def start(self, command, args, workspace, env=None):
        self.started = (command, args, workspace, env)
        if self.fail_start:
            raise RuntimeError("cli refused")
        with open(self.path, "w") as fh:
            fh.write("{}\n")

    async def run_record_turn(self, text):
        self.sent = text
        return self.cause

    async def stop(self):
        self.stopped = True


class _FakeParent:
    def __init__(self, fork, seen):
        self.fork, self.seen = fork, seen
        self.start_spec = ("claude", ["-x"], "/ws", {"E": "1"})

    def record_fork(self, *, fork_id, allow_write, dispatch_mcp=None, cut=None):
        self.seen.update(fork_id=fork_id, cut=cut, listed=None)
        return self.fork


@pytest.mark.asyncio
@pytest.mark.parametrize("cause, fail_start, ok", [
    ("success", False, True), ("error", False, False), ("success", True, False)])
async def test_run_fork_lists_first_deletes_after_and_reports(tmp_path, cause, fail_start, ok):
    store = record_fork.RecordStore(str(tmp_path))
    fork = _FakeFork(str(tmp_path / "f-1.jsonl"), cause=cause, fail_start=fail_start)
    seen: dict = {}
    real_add = store.add_fork

    def add(fork_id, entry):
        seen.setdefault("listed_before_start", fork.started is False)
        real_add(fork_id, entry)
    store.add_fork = add
    outcome = await record_fork.run_fork(_FakeParent(fork, seen), "REC", store=store,
                                         allow_write=lambda p: True, env={"E": "fork"}, cut="u-1")
    assert outcome.ok is ok
    assert seen["listed_before_start"] is True and seen["cut"] == "u-1"
    assert fork.started[3] == {"E": "fork"}
    assert fork.stopped is True
    assert not os.path.exists(fork.path)
    assert store.forks() == {}


@pytest.mark.asyncio
async def test_run_fork_times_out_and_still_cleans_up(tmp_path):
    store = record_fork.RecordStore(str(tmp_path))
    fork = _FakeFork(str(tmp_path / "f-2.jsonl"))

    async def hang(text):
        await asyncio.sleep(10)
    fork.run_record_turn = hang
    outcome = await record_fork.run_fork(_FakeParent(fork, {}), "REC", store=store,
                                         allow_write=lambda p: True, timeout=0.05)
    assert outcome.ok is False and "timed out" in outcome.detail
    assert fork.stopped and not os.path.exists(fork.path) and store.forks() == {}


# ---------------------------------------------------------------------------
# The manager: fork path, fallback, marker
# ---------------------------------------------------------------------------


class _Forkable:
    """Stands in for SDKTransport / CodexTransport (``can_fork_record``)."""
    can_fork_record = True

    def __init__(self):
        self.record_cut = "cut-1"


# Record eligibility is by transport class name (``_WORKER_RECORD_TRANSPORTS``).
_ForkableTransport = type("SDKTransport", (_Forkable,), {})


def _write_transcript(path, turns):
    with open(path, "w", encoding="utf-8") as fh:
        for dispatch_id, tool_rows in turns:
            for idx, tr in enumerate(tool_rows):
                fh.write(json.dumps({
                    "source": HANDLE, "content": f"[Tool: {tr['tool_name']}]",
                    "timestamp": "2026-12-17T10:00:00+00:00", "chunk_type": "tool_activity",
                    "metadata": {"tool_call_id": f"{dispatch_id}{idx}", **tr},
                    "dispatch_id": dispatch_id}) + "\n")
            fh.write(json.dumps({"source": HANDLE, "content": "done",
                                 "timestamp": "2026-12-17T10:00:01+00:00",
                                 "chunk_type": "response", "dispatch_id": dispatch_id}) + "\n")
            fh.write(json.dumps({"source": HANDLE, "content": "",
                                 "timestamp": "2026-12-17T10:00:02+00:00",
                                 "chunk_type": "turn_complete", "dispatch_id": dispatch_id}) + "\n")


def _rig(tmp_path, *, transport=None, outcome=True):
    ws = tmp_path / "ws"
    (ws / "orbital" / "instructions").mkdir(parents=True)
    (ws / "orbital" / "instructions" / "project_goals.md").write_text("# Goals\n- ship\n")
    (ws / "orbital" / "PROJECT_STATE.md").write_text("# State\n")
    data = tmp_path / "data"
    data.mkdir()
    sub = MagicMock()
    sub.send = AsyncMock(return_value="Message sent")
    sub.list_active = MagicMock(return_value=[])
    sub.run_record_fork = AsyncMock(return_value=record_fork.ForkOutcome(
        outcome, "" if outcome else "the fork's turn ended error"))
    adapter = MagicMock()
    adapter._transport = transport if transport is not None else _ForkableTransport()
    sub._adapters = {make_session_key(PROJECT, SID): {HANDLE: adapter}}
    transcript = MagicMock()
    transcript.filepath = str(tmp_path / "t.jsonl")
    sub._transcripts = {(PROJECT, SID, HANDLE): transcript}
    project_store = MagicMock()
    project_store._data_dir = str(data)
    project_store.get_project = MagicMock(return_value={"workspace": str(ws)})
    mgr = AgentManager(project_store=project_store, ws_manager=MagicMock(),
                       sub_agent_manager=sub, activity_translator=MagicMock(),
                       process_manager=MagicMock())
    session = Session.new(SID, str(ws))
    session.pinned_target = HANDLE
    mgr._handles[make_session_key(PROJECT, SID)] = ProjectHandle(
        session=session, loop=MagicMock(), provider=MagicMock(), registry=MagicMock(),
        context_manager=MagicMock(), interceptor=None, task=None)
    return mgr, sub, session, ws, record_fork.store_for(project_store)


async def _user_turn(mgr, session, tmp_path, dispatch_id, text, turns):
    persist_user_row(session, text)
    session.append(_marker(dispatch_id, text))
    _write_transcript(str(tmp_path / "t.jsonl"), turns)
    display = f"[Sub-agent] {HANDLE} completed. Summary: Done. Transcript: t.jsonl."
    await mgr.inject_system_message(
        PROJECT, display, session_id=SID,
        meta={"event": "sub_agent_terminal", "kind": "completed", "display_content": display,
              "reply": "Done", "suppress_wake": True})
    for _ in range(30):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_a_forkable_worker_records_on_a_fork_and_the_session_takes_no_message(tmp_path):
    mgr, sub, session, ws, store = _rig(tmp_path)
    turns = [("d1", [{"tool_name": "Edit", "arguments": {"file_path": "src/a.py"}}])]
    await _user_turn(mgr, session, tmp_path, "d1", "fix the bug in a", turns)

    sub.send.assert_not_awaited()                       # nothing to the session itself
    sub.run_record_fork.assert_awaited_once()
    args, kwargs = sub.run_record_fork.call_args
    assert args[:3] == (PROJECT, SID, HANDLE)
    text = args[3]
    assert text.startswith("[Orbital memory] Your last turn is ending.")
    assert "Files this turn changed: src/a.py\n" in text
    assert ('This turn began with the user\'s message that starts: "fix the bug in a". '
            "Everything before it is already recorded.\n") in text
    assert kwargs["cut"] == "cut-1" and kwargs["workspace"] == str(ws)
    assert not any(r.get("_kind") == MEMORY_RECORD_KIND for r in session.get_messages())
    key = record_fork.session_key(PROJECT, SID, HANDLE)
    assert store.session_state(key)["recorded_through"] == "d1"

    # Turn 2: the boundary and the files start after turn 1.
    turns.append(("d2", [{"tool_name": "Write", "arguments": {"file_path": "src/b.py"}}]))
    await _user_turn(mgr, session, tmp_path, "d2", "now b", turns)
    text = sub.run_record_fork.call_args.args[3]
    assert "Files this turn changed: src/b.py\n" in text
    assert 'starts: "now b". Everything before it is already recorded.' in text
    assert store.session_state(key)["recorded_through"] == "d2"


@pytest.mark.asyncio
async def test_a_failed_fork_sends_nothing_falls_back_and_the_next_record_covers_both(tmp_path):
    mgr, sub, session, ws, store = _rig(tmp_path, outcome=False)
    turns = [("d1", [{"tool_name": "Edit", "arguments": {"file_path": "src/a.py"}}])]
    await _user_turn(mgr, session, tmp_path, "d1", "first ask", turns)
    sub.send.assert_not_awaited()
    key = record_fork.session_key(PROJECT, SID, HANDLE)
    assert store.fork_off(key) is True
    assert "recorded_through" not in store.session_state(key)

    turns.append(("d2", [{"tool_name": "Edit", "arguments": {"file_path": "src/b.py"}}]))
    await _user_turn(mgr, session, tmp_path, "d2", "second ask", turns)
    assert sub.run_record_fork.await_count == 1          # never retried on a fork
    sub.send.assert_awaited_once()                       # today's in-session path
    text = sub.send.call_args.args[2]
    assert "Files this turn changed: src/a.py, src/b.py\n" in text
    assert 'The turns since the user\'s message that starts: "first ask" are not recorded yet' in text


@pytest.mark.asyncio
async def test_a_turn_that_wrote_memory_itself_moves_the_marker(tmp_path):
    mgr, sub, session, ws, store = _rig(tmp_path)
    turns = [("d1", [{"tool_name": "Edit", "arguments": {"file_path": "orbital/PROJECT_STATE.md"}}])]
    await _user_turn(mgr, session, tmp_path, "d1", "remember this", turns)
    sub.run_record_fork.assert_not_awaited()
    key = record_fork.session_key(PROJECT, SID, HANDLE)
    assert store.session_state(key)["recorded_through"] == "d1"
    turns.append(("d2", [{"tool_name": "Edit", "arguments": {"file_path": "src/c.py"}}]))
    await _user_turn(mgr, session, tmp_path, "d2", "then c", turns)
    text = sub.run_record_fork.call_args.args[3]
    assert "Files this turn changed: src/c.py\n" in text and 'starts: "then c". Everything' in text


@pytest.mark.asyncio
async def test_a_worker_that_cannot_fork_keeps_the_in_session_record_with_the_boundary(tmp_path):
    class SDKTransport:  # eligible by name, no fork capability (pre-224 shape)
        pass
    mgr, sub, session, ws, store = _rig(tmp_path, transport=SDKTransport())
    await _user_turn(mgr, session, tmp_path, "d1", "plain",
                     [("d1", [{"tool_name": "Edit", "arguments": {"file_path": "x.py"}}])])
    sub.run_record_fork.assert_not_awaited()
    sub.send.assert_awaited_once()
    assert 'starts: "plain". Everything before it is already recorded.' in sub.send.call_args.args[2]


@pytest.mark.asyncio
async def test_after_a_fork_the_index_archive_lines_come_back_and_places_are_offered(tmp_path, monkeypatch):
    from agent_os.agent import memory_editor
    mgr, sub, session, ws, store = _rig(tmp_path)
    notes = MagicMock(places=["src/"], dead=[])
    monkeypatch.setattr(memory_editor, "index_notes_async", AsyncMock(return_value=notes))
    kept, offered = [], []
    monkeypatch.setattr(memory_editor, "read_index", lambda w: "BEFORE")
    monkeypatch.setattr(memory_editor, "keep_index_archive_lines",
                        lambda w, before: kept.append(before))
    monkeypatch.setattr(memory_editor, "mark_offered", lambda d, places: offered.append(places))
    await _user_turn(mgr, session, tmp_path, "d1", "go",
                     [("d1", [{"tool_name": "Edit", "arguments": {"file_path": "src/a.py"}}])])
    assert kept == ["BEFORE"] and offered == [["src/"]]


@pytest.mark.asyncio
async def test_after_a_fork_drafted_the_goals_the_confirm_card_is_posted(tmp_path, monkeypatch):
    mgr, sub, session, ws, store = _rig(tmp_path)
    goals = ws / "orbital" / "instructions" / "project_goals.md"
    goals.unlink()

    async def draft(*a, **k):
        goals.write_text("# Goals\n- drafted\n")
        return record_fork.ForkOutcome(True)
    sub.run_record_fork = AsyncMock(side_effect=draft)
    mgr._confirm_goals = AsyncMock()
    await _user_turn(mgr, session, tmp_path, "d1", "start",
                     [("d1", [{"tool_name": "Edit", "arguments": {"file_path": "a.py"}}])])
    assert "project_goals.md" in sub.run_record_fork.call_args.args[3]
    mgr._confirm_goals.assert_awaited_once_with(PROJECT, SID)


@pytest.mark.asyncio
async def test_two_records_of_one_project_run_one_after_the_other(tmp_path):
    mgr, sub, session, ws, store = _rig(tmp_path)
    running, peak = 0, 0

    async def slow(*a, **k):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.02)
        running -= 1
        return record_fork.ForkOutcome(True)
    sub.run_record_fork = AsyncMock(side_effect=slow)
    for _ in range(2):
        await mgr._send_worker_memory_record(
            PROJECT, SID, HANDLE, [], workspace=str(ws), session=session, cut="c")
    await asyncio.gather(*[mgr._send_worker_memory_record(
        PROJECT, SID, HANDLE, [], workspace=str(ws), session=session, cut="c") for _ in range(3)])
    assert peak == 1


def test_the_start_sweep_runs_when_the_daemon_starts(tmp_path):
    mgr, sub, session, ws, store = _rig(tmp_path)
    left = tmp_path / "left.jsonl"
    left.write_text("{}\n")
    store.add_fork("x", {"agent": "claude-code", "native_id": "left", "path": str(left)})

    async def run():
        mgr.start_eviction()
        mgr._eviction_task.cancel()
    asyncio.run(run())
    assert not left.exists() and store.forks() == {}


# ---------------------------------------------------------------------------
# The fork's dispatch token, and the manager's wiring of it
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_record_fork_mints_a_refusing_token_and_revokes_it(tmp_path, monkeypatch):
    from agent_os.daemon_v2.dispatch_tools import DispatchContext
    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
    sam = SubAgentManager.__new__(SubAgentManager)
    parent_ctx = DispatchContext(PROJECT, SID, HANDLE, agents=("codex",))
    sam._dispatch_tokens = {"parent-token": parent_ctx}
    transport = _ForkableTransport()
    transport.dispatch_mcp = {"url": "u", "token": "parent-token", "connectors": True}
    transport.start_spec = ("codex", [], str(tmp_path), {"ORBITAL_DISPATCH_TOKEN": "parent-token"})
    adapter = MagicMock(_transport=transport, _dispatch_token="parent-token")
    sam._adapters = {make_session_key(PROJECT, SID): {HANDLE: adapter}}
    seen = {}

    async def fake_run_fork(parent, text, **kw):
        token = kw["dispatch_mcp"]["token"]
        seen.update(kw, token=token, ctx=sam._dispatch_tokens.get(token))
        return record_fork.ForkOutcome(True)
    monkeypatch.setattr(record_fork, "run_fork", fake_run_fork)
    out = await sam.run_record_fork(PROJECT, SID, HANDLE, "REC", workspace=str(tmp_path),
                                    cut="c9")
    assert out.ok and seen["cut"] == "c9"
    assert seen["token"] != "parent-token" and seen["ctx"].record_fork is True
    assert seen["ctx"].agents == ("codex",)                 # same tool list as the parent
    assert seen["dispatch_mcp"]["connectors"] is True
    assert seen["env"]["ORBITAL_DISPATCH_TOKEN"] == seen["token"]
    assert set(sam._dispatch_tokens) == {"parent-token"}    # revoked after


@pytest.mark.asyncio
async def test_a_record_fork_token_lists_the_same_tools_and_refuses_every_call():
    from agent_os.daemon_v2.dispatch_tools import DispatchContext, DispatchServer, RECORD_FORK_TEXT
    sam = MagicMock()
    parent = DispatchContext(PROJECT, SID, HANDLE, agents=("codex",))
    fork = DispatchContext(PROJECT, SID, HANDLE, agents=("codex",), record_fork=True)
    contexts = {"p": parent, "f": fork}
    server = DispatchServer(sam)
    names = {}
    for token in ("p", "f"):
        server._context_of = lambda ctx, t=token: contexts[t]
        names[token] = [t.name for t in await server._mcp.list_tools()]
    assert names["p"] == names["f"]
    server._context_of = lambda ctx: fork
    result = await server._mcp.call_tool("dispatch", {"agent": "codex", "task": "x"})
    assert result.isError and result.content[0].text == RECORD_FORK_TEXT


# ---------------------------------------------------------------------------
# The pinned agent's standing instruction
# ---------------------------------------------------------------------------


def test_the_fork_path_agent_is_told_orbital_records_in_the_background(tmp_path):
    from agent_os.agent.sub_agent_prompt import render_sub_agent_prompt
    fork_text = render_sub_agent_prompt(str(tmp_path), None, HANDLE, [HANDLE], pinned=True,
                                        background_record=True)
    old_text = render_sub_agent_prompt(str(tmp_path), None, HANDLE, [HANDLE], pinned=True)
    assert "Orbital records them in the background" in fork_text
    assert "write them only when the user asks you to record something" in fork_text
    assert "read them to answer whether something was recorded" in fork_text
    assert "the change is recorded after your turn" in fork_text
    assert "Orbital sends an \"[Orbital memory]\" message asking" not in fork_text
    # Every other agent keeps today's text.
    assert "Orbital sends an \"[Orbital memory]\" message asking" in old_text
    assert "record the change when your turn ends" in old_text


def test_which_agents_record_on_a_fork():
    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager

    def manifest(transport, mode="pipe"):
        return MagicMock(runtime=MagicMock(transport=transport, mode=mode))
    assert SubAgentManager._records_on_fork(manifest("sdk")) is True
    assert SubAgentManager._records_on_fork(manifest("auto", "pipe")) is True
    assert SubAgentManager._records_on_fork(manifest("codex-appserver")) is True
    for other in ("acp-sdk", "pi-rpc", "pty", "pipe"):
        assert SubAgentManager._records_on_fork(manifest(other)) is False


def test_only_claude_code_and_codex_can_fork_their_record_in_this_build():
    from agent_os.agent.transports.acp_sdk_transport import ACPSDKTransport
    from agent_os.agent.transports.base import AgentTransport
    from agent_os.agent.transports.pi_rpc_transport import PiRPCTransport
    assert AgentTransport.can_fork_record is False
    assert ACPSDKTransport.can_fork_record is False
    assert PiRPCTransport.can_fork_record is False
    assert sdk.SDKTransport().can_fork_record is True
    assert CodexTransport().can_fork_record is True
    # A one-off question is never forked either.
    assert sdk.SDKTransport(ephemeral=True).can_fork_record is False
    assert CodexTransport(ephemeral=True).can_fork_record is False
