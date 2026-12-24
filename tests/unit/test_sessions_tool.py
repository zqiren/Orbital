# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regression tests for management-agent sibling-session tools (spec 019)."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent_os.agent.tools.sessions_tool import (
    ListSessionsTool, ReadSessionTool, SearchProject, SearchScope,
)
from agent_os.daemon_v2.agent_manager import AgentManager
from agent_os.daemon_v2.models import AgentConfig, Autonomy, make_session_key


def _result(tool, **arguments):
    return json.loads(tool.execute(**arguments).content)


def _scope(list_sessions, workspace="/nowhere"):
    """The scope of a caller whose installation has the one project ``p1``."""
    return lambda: SearchScope(current_id="p1", projects=(SearchProject(
        project_id="p1", name="Shop", workspace=str(workspace),
        list_sessions=list_sessions),))


def _rows():
    return [
        {
            "session_id": "current",
            "session_uuid": "current",
            "name": "Current",
            "origin": "chat",
            "status": "running",
            "last_activity_at": "2026-07-14T12:00:00+00:00",
        },
        {
            "session_id": "legacy-facing-id",
            "session_uuid": "legacy_uuid",
            "name": "beta",
            "origin": "cold_start",
            "status": "idle",
            "last_activity_at": "2026-07-13T12:00:00Z",
        },
        {
            "session_id": "alpha_uuid",
            "session_uuid": "alpha_uuid",
            "name": "Alpha",
            "origin": "queue",
            "status": "waiting",
            "last_activity_at": "2026-07-12T12:00:00+00:00",
        },
        {
            "session_id": "undated",
            "session_uuid": "undated",
            "name": None,
            "origin": "chat",
            "status": "idle",
            "last_activity_at": None,
        },
    ]


class TestListSessionsTool:
    def test_excludes_self_by_default_and_can_include_it(self):
        tool = ListSessionsTool(scope=_scope(_rows), current_session_id="current")

        default = _result(tool)
        included = _result(tool, include_self=True)

        assert [row["session_uuid"] for row in default["sessions"]] == [
            "legacy_uuid", "alpha_uuid", "undated",
        ]
        assert default["total_available"] == default["returned"] == 3
        assert included["sessions"][0]["session_uuid"] == "current"
        assert included["total_available"] == included["returned"] == 4

    def test_limit_since_and_null_timestamp_are_deterministic(self):
        tool = ListSessionsTool(scope=_scope(_rows), current_session_id="current")

        result = _result(
            tool,
            since="2026-07-12T12:00:00Z",
            limit=1,
            include_self=True,
        )

        assert [row["session_uuid"] for row in result["sessions"]] == ["current"]
        assert result["total_available"] == 3
        assert result["returned"] == 1

    def test_name_sort_is_case_insensitive_and_none_last(self):
        tool = ListSessionsTool(scope=_scope(_rows), current_session_id="current")

        result = _result(tool, sort="name")

        assert [row["session_uuid"] for row in result["sessions"]] == [
            "alpha_uuid", "legacy_uuid", "undated",
        ]

    def test_invalid_since_is_returned_as_tool_error(self):
        tool = ListSessionsTool(scope=_scope(_rows), current_session_id="current")

        assert tool.execute(since="yesterday").content.startswith("Error:")


@pytest.fixture
def session_workspace(tmp_path):
    sessions = tmp_path / "orbital" / "sessions"
    sessions.mkdir(parents=True)

    records = [
        {"role": "meta", "event": "session_start", "name": "Sibling"},
        {"role": "user", "source": "user", "timestamp": "t1", "content": "first"},
        {"role": "assistant", "source": "management", "timestamp": "t2", "content": "Needle one"},
        {
            "role": "user",
            "source": "user",
            "timestamp": "t3",
            "content": [
                {"type": "text", "text": "A MULTIMODAL needle"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ],
        },
        {
            "role": "assistant",
            "source": "management",
            "timestamp": "t4",
            "content": "x" * 4100,
            "tool_call_id": "call-1",
            "tool_calls": [{"id": "call-2", "function": {"name": "read"}}],
        },
        {"role": "tool", "source": "tool", "timestamp": "t5", "content": "last"},
    ]
    path = sessions / "legacy_uuid.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for record in records[:2]:
            stream.write(json.dumps(record) + "\n")
        stream.write("{broken json\n\n")
        for record in records[2:]:
            stream.write(json.dumps(record) + "\n")

    # Present on disk but absent from the authoritative management listing.
    (sessions / "worker_fanout-0.jsonl").write_text(
        json.dumps({"role": "user", "content": "worker secret"}) + "\n",
        encoding="utf-8",
    )
    return tmp_path


def _read_tool(workspace):
    return ReadSessionTool(scope=_scope(workspace=workspace, list_sessions=
        lambda: [
            {
                "session_id": "legacy-facing-id",
                "session_uuid": "legacy_uuid",
                "name": "Sibling",
                "origin": "chat",
                "status": "idle",
                "last_activity_at": "2026-07-14T12:00:00Z",
            }
        ],
    ))


class TestReadSessionTool:
    @pytest.mark.parametrize(
        "stem",
        [
            "../legacy_uuid",
            "..",
            "legacy..uuid",
            "/tmp/legacy_uuid",
            "nested/session",
            "bad stem",
        ],
    )
    def test_rejects_traversal_and_unsafe_stems(self, session_workspace, stem):
        result = _read_tool(session_workspace).execute(session_uuid=stem)
        assert result.content.startswith("Error:")

    @pytest.mark.parametrize("stem", ["unknown", "worker_fanout-0"])
    def test_rejects_unknown_or_worker_stems(self, session_workspace, stem):
        result = _read_tool(session_workspace).execute(session_uuid=stem)
        assert "not available" in result.content

    def test_rejects_negative_offset(self, session_workspace):
        result = _read_tool(session_workspace).execute(
            session_uuid="legacy_uuid", offset=-1
        )
        assert "non-negative integer" in result.content

    def test_excludes_meta_and_malformed_records(self, session_workspace):
        result = _result(_read_tool(session_workspace), session_uuid="legacy_uuid")

        assert result["total_matches"] == 5
        assert [message["role"] for message in result["messages"]] == [
            "user", "assistant", "user", "assistant", "tool",
        ]
        assert all("event" not in message for message in result["messages"])

    def test_literal_filter_is_case_insensitive_and_searches_multimodal_cells(
        self, session_workspace
    ):
        result = _result(
            _read_tool(session_workspace),
            session_uuid="legacy_uuid",
            grep="NeEdLe",
        )

        assert result["total_matches"] == 2
        assert [message["timestamp"] for message in result["messages"]] == ["t2", "t3"]

    def test_tail_pagination_returns_chronological_pages(self, session_workspace):
        tool = _read_tool(session_workspace)

        newest = _result(tool, session_uuid="legacy_uuid", limit=2)
        older = _result(tool, session_uuid="legacy_uuid", limit=2, offset=2)
        oldest = _result(tool, session_uuid="legacy_uuid", limit=2, offset=4)

        assert [message["timestamp"] for message in newest["messages"]] == ["t4", "t5"]
        assert newest["next_offset"] == 2
        assert [message["timestamp"] for message in older["messages"]] == ["t2", "t3"]
        assert older["next_offset"] == 4
        assert [message["timestamp"] for message in oldest["messages"]] == ["t1"]
        assert "next_offset" not in oldest

    def test_long_content_is_explicitly_truncated_and_tool_fields_preserved(
        self, session_workspace
    ):
        result = _result(
            _read_tool(session_workspace),
            session_uuid="legacy_uuid",
            grep="xxxx",
        )
        message = result["messages"][0]

        assert len(message["content"]) == 4000
        assert message["content"].endswith("chars]")
        assert "TRUNCATED" in message["content"]
        assert message["tool_call_id"] == "call-1"
        assert message["tool_calls"][0]["id"] == "call-2"


def _write_materialized_session(path, content="session content"):
    path.write_text(
        json.dumps({
            "role": "user",
            "source": "user",
            "timestamp": "2026-07-14T12:00:00Z",
            "content": content,
        }) + "\n",
        encoding="utf-8",
    )


def _authorized_read_tool(workspace, stem):
    return ReadSessionTool(scope=_scope(workspace=workspace, list_sessions=lambda: [{
            "session_id": stem,
            "session_uuid": stem,
            "name": None,
            "origin": "chat",
            "status": "idle",
            "last_activity_at": "2026-07-14T12:00:00Z",
        }]))


class TestSessionSymlinkSecurity:
    def test_external_sessions_root_is_never_authorized_or_read(self, tmp_path):
        workspace = tmp_path / "workspace"
        orbital = workspace / "orbital"
        external = tmp_path / "other-project-sessions"
        orbital.mkdir(parents=True)
        external.mkdir()
        _write_materialized_session(external / "foreign.jsonl", "foreign secret")
        (orbital / "sessions").symlink_to(external, target_is_directory=True)

        manager = _manager(workspace)
        assert manager.list_sessions("project-1") == []

        result = _authorized_read_tool(workspace, "foreign").execute(
            session_uuid="foreign"
        )
        assert result.content.startswith("Error:")
        assert "foreign secret" not in result.content

    def test_entry_symlink_escaping_sessions_root_is_excluded_and_unreadable(self, tmp_path):
        workspace = tmp_path / "workspace"
        sessions = workspace / "orbital" / "sessions"
        sessions.mkdir(parents=True)
        external = tmp_path / "outside.jsonl"
        _write_materialized_session(external, "outside secret")
        (sessions / "alias.jsonl").symlink_to(external)

        manager = _manager(workspace)
        assert manager.list_sessions("project-1") == []

        result = _authorized_read_tool(workspace, "alias").execute(
            session_uuid="alias"
        )
        assert result.content.startswith("Error:")
        assert "outside secret" not in result.content

    def test_worker_alias_symlink_cannot_hide_resolved_worker_identity(self, tmp_path):
        workspace = tmp_path / "workspace"
        sessions = workspace / "orbital" / "sessions"
        sessions.mkdir(parents=True)
        worker_stem = "worker_worker_deadbeef_0_cafebabe"
        worker = sessions / f"{worker_stem}.jsonl"
        _write_materialized_session(worker, "worker secret")
        (sessions / "friendly-session.jsonl").symlink_to(worker.name)

        manager = _manager(workspace)
        assert manager.list_sessions("project-1") == []

        result = _authorized_read_tool(workspace, "friendly-session").execute(
            session_uuid="friendly-session"
        )
        assert result.content.startswith("Error:")
        assert "worker secret" not in result.content


def _manager(workspace):
    project_store = MagicMock()
    project_store.get_project.return_value = {
        "workspace": str(workspace),
        "model": "gpt-4o",
        "api_key": "test",
    }
    manager = AgentManager(
        project_store=project_store,
        ws_manager=MagicMock(),
        sub_agent_manager=MagicMock(),
        activity_translator=MagicMock(),
        process_manager=MagicMock(),
        provider_registry=MagicMock(),
    )
    manager._platform_provider = None
    manager._user_credential_store = None
    manager._browser_manager = None
    manager._trigger_manager = None
    return manager


class TestRegistration:
    def test_management_registry_has_both_session_tools(self, tmp_path):
        from agent_os.agent.tools.registry import ToolRegistry

        manager = _manager(tmp_path)
        manager.list_sessions = MagicMock(return_value=[])
        registry = ToolRegistry()
        config = AgentConfig(
            workspace=str(tmp_path),
            model="gpt-4o",
            api_key="test",
            autonomy=Autonomy.HANDS_OFF,
        )

        manager._register_tools(
            registry, config, project_id="project-1", session_id="current"
        )

        assert {"list_sessions", "read_session"} <= set(registry.tool_names())
        assert registry._tools["list_sessions"]._current_session_id == "current"

    def test_native_worker_registry_excludes_session_tools(self, tmp_path):
        manager = _manager(tmp_path)
        handle = SimpleNamespace(
            loop=SimpleNamespace(_utility_provider=MagicMock()),
        )
        manager._handles[make_session_key("project-1", "current")] = handle

        deps = manager.build_worker_deps("project-1", "current")
        registry = deps.make_tool_registry(None, None, "worker:fanout-0")

        assert "list_sessions" not in registry.tool_names()
        assert "read_session" not in registry.tool_names()


# ---------------------------------------------------------------------------
# read_session `since` (spec 089 §4.2): the memory editor reads only what
# happened after its last run.
# ---------------------------------------------------------------------------


@pytest.fixture
def dated_session_workspace(tmp_path):
    sessions = tmp_path / "orbital" / "sessions"
    sessions.mkdir(parents=True)
    records = [
        {"role": "meta", "event": "session_start", "timestamp": "2026-09-17T09:00:00+00:00"},
        {"role": "user", "timestamp": "2026-09-17T10:00:00+00:00", "content": "old ask"},
        {"role": "assistant", "timestamp": "2026-09-17T10:01:00Z", "content": "old answer"},
        {"role": "user", "content": "no timestamp"},
        {"role": "user", "timestamp": "2026-09-18T08:00:00+00:00", "content": "booth prep done"},
        {"role": "assistant", "timestamp": "2026-09-18T08:05:00+08:00", "content": "noted, booth"},
    ]
    with (sessions / "legacy_uuid.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    return tmp_path


class TestReadSessionSince:
    def test_since_keeps_only_newer_messages(self, dated_session_workspace):
        result = _result(
            _read_tool(dated_session_workspace),
            session_uuid="legacy_uuid",
            since="2026-09-18T00:00:00Z",
        )
        assert [m["content"] for m in result["messages"]] == ["booth prep done", "noted, booth"]
        assert result["total_matches"] == 2

    def test_since_compares_instants_across_timezones(self, dated_session_workspace):
        # 08:05+08:00 is 00:05Z — after 00:00Z, before 01:00Z.
        result = _result(
            _read_tool(dated_session_workspace),
            session_uuid="legacy_uuid",
            since="2026-09-18T01:00:00Z",
        )
        assert [m["content"] for m in result["messages"]] == ["booth prep done"]

    def test_since_combines_with_grep(self, dated_session_workspace):
        result = _result(
            _read_tool(dated_session_workspace),
            session_uuid="legacy_uuid",
            since="2026-09-17T00:00:00Z",
            grep="booth",
        )
        assert result["total_matches"] == 2

    def test_without_since_undated_messages_still_count(self, dated_session_workspace):
        result = _result(_read_tool(dated_session_workspace), session_uuid="legacy_uuid")
        assert result["total_matches"] == 5

    def test_invalid_since_is_a_tool_error(self, dated_session_workspace):
        result = _read_tool(dated_session_workspace).execute(
            session_uuid="legacy_uuid", since="yesterday")
        assert result.content.startswith("Error:")
        assert "since" in result.content

    def test_schema_advertises_since(self):
        tool = ReadSessionTool(scope=_scope(lambda: []))
        assert "since" in tool.parameters["properties"]


# ---------------------------------------------------------------------------
# list_sessions `grep` (2026-12-03): one call searches the conversation of
# every session in the project; read_session with the same grep opens one.
# ---------------------------------------------------------------------------

from agent_os.agent.tools.sessions_tool import session_tools  # noqa: E402


def _write_log(workspace, stem, records):
    sessions = workspace / "orbital" / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    with (sessions / f"{stem}.jsonl").open("w", encoding="utf-8") as stream:
        stream.write(json.dumps({"role": "meta", "event": "session_start",
                                 "session_uuid": stem}) + "\n")
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _row(stem, when, name=None):
    return {"session_id": stem, "session_uuid": stem, "name": name or stem,
            "origin": "chat", "status": "idle", "last_activity_at": when}


def _user(text, ts="2026-11-01T10:00:00+00:00", **extra):
    return {"role": "user", "source": "user", "timestamp": ts, "content": text, **extra}


def _reply(text, ts="2026-11-01T10:01:00+00:00"):
    return {"role": "assistant", "source": "management", "timestamp": ts, "content": text}


def _worker_reply(handle, reply, ts="2026-11-01T10:02:00+00:00"):
    guidance = (" The user can already see this summary in chat as the sub-agent's "
                "own message — do NOT repeat or re-summarize it.")
    return {
        "role": "system", "source": "daemon", "timestamp": ts,
        "content": (f"[Sub-agent] {handle} completed. Summary: {reply}. "
                    f"Transcript: /ws/orbital/sub_agents/{handle}/t.jsonl.{guidance}"),
        "_meta": {"event": "sub_agent_terminal", "kind": "completed",
                  "display_content": f"[Sub-agent] {handle} completed. Summary: {reply[:500]}.",
                  "reply": reply},
    }


def _lister(rows):
    return lambda: [dict(r) for r in rows]


def _grep_tool(workspace, rows, current="current"):
    tool, _read = session_tools(scope=_scope(_lister(rows), workspace),
                                current_session_id=current)
    return tool


class TestListSessionsGrep:
    def test_finds_the_term_across_sessions_newest_first(self, tmp_path):
        _write_log(tmp_path, "old", [_user("set up the Kafka consumer"), _reply("done")])
        _write_log(tmp_path, "mid", [_user("unrelated chat"), _reply("ok")])
        _write_log(tmp_path, "new", [_user("why is kafka lagging?"),
                                      _reply("The KAFKA lag comes from the retry loop.")])
        rows = [_row("old", "2026-11-01T10:00:00Z"), _row("mid", "2026-11-02T10:00:00Z"),
                _row("new", "2026-11-03T10:00:00Z")]

        result = _result(_grep_tool(tmp_path, rows), grep="Kafka")

        assert [s["session_uuid"] for s in result["sessions"]] == ["new", "old"]
        assert [s["match_count"] for s in result["sessions"]] == [2, 1]
        # The existing list fields ride along.
        for field in ("session_id", "session_uuid", "name", "origin", "status",
                      "last_activity_at"):
            assert field in result["sessions"][0]
        assert "more" not in result

    def test_chinese_term_matches(self, tmp_path):
        _write_log(tmp_path, "cn", [_user("统计三家品牌在华东的门店数量"),
                                     _reply("华东门店一共 412 家。")])
        _write_log(tmp_path, "en", [_user("count the stores")])
        rows = [_row("cn", "2026-11-01T10:00:00Z"), _row("en", "2026-11-02T10:00:00Z")]

        result = _result(_grep_tool(tmp_path, rows), grep="华东")

        [hit] = result["sessions"]
        assert hit["session_uuid"] == "cn"
        assert hit["match_count"] == 2
        assert "华东门店一共" in hit["snippets"][-1]["text"]

    def test_tool_output_tool_arguments_meta_and_bookkeeping_never_match(self, tmp_path):
        term = "zebrafish"
        _write_log(tmp_path, "noise", [
            _user("hello"),
            {"role": "assistant", "source": "management", "content": None,
             "tool_calls": [{"id": "c1", "type": "function", "function": {
                 "name": "grep", "arguments": json.dumps({"pattern": term})}}]},
            {"role": "tool", "source": "management", "tool_call_id": "c1",
             "content": f"src/{term}.py:1: import {term}"},
            {"role": "meta", "event": "session_start", "name": term},
            {"role": "system", "source": "daemon", "content": f"[Sub-agent] Message sent to codex: \"{term}\"."},
            {"role": "user", "source": "daemon", "_kind": "memory_record",
             "content": f"[Orbital memory] {term}"},
            {"role": "assistant", "source": "management", "_kind": "memory_record",
             "content": f"recorded {term}"},
            {"role": "user", "source": "daemon", "_meta": {"event": "memory_task"},
             "content": f"Tidy {term}"},
        ])
        rows = [_row("noise", "2026-11-01T10:00:00Z")]

        result = _result(_grep_tool(tmp_path, rows), grep=term)

        assert result["sessions"] == []
        assert result["matched"] == 0

    def test_a_workers_reply_matches_but_the_daemon_wrapper_does_not(self, tmp_path):
        _write_log(tmp_path, "pinned", [
            _user("Reply with exactly one word: GAMMA.", target="codex"),
            _worker_reply("codex", "GAMMA"),
        ])
        rows = [_row("pinned", "2026-11-01T10:00:00Z")]
        tool = _grep_tool(tmp_path, rows)

        hit = _result(tool, grep="gamma")["sessions"][0]
        assert hit["match_count"] == 2
        assert [s["by"] for s in hit["snippets"]] == ["user", "codex"]
        assert hit["snippets"][1]["text"] == "GAMMA"
        # The wrapper's own words (transcript path, steering guidance) are not
        # what anyone said.
        assert _result(tool, grep="transcript")["matched"] == 0
        assert _result(tool, grep="re-summarize")["matched"] == 0

    def test_snippet_is_centred_on_the_hit_and_about_160_chars(self, tmp_path):
        text = "a" * 400 + "NEEDLE" + "b" * 400
        _write_log(tmp_path, "long", [_user(text)])
        rows = [_row("long", "2026-11-01T10:00:00Z")]

        [snippet] = _result(_grep_tool(tmp_path, rows), grep="needle")["sessions"][0]["snippets"]

        body = snippet["text"].strip("…")
        assert snippet["text"].startswith("…") and snippet["text"].endswith("…")
        assert len(body) == 160
        before, _, after = body.partition("NEEDLE")
        assert abs(len(before) - len(after)) <= 1
        assert snippet["by"] == "user"
        assert snippet["timestamp"].startswith("2026-11-01T10:00")

    def test_snippet_near_the_start_has_no_leading_ellipsis_and_keeps_code_points(self, tmp_path):
        text = "开头 NEEDLE 😀" + "中" * 300
        _write_log(tmp_path, "cjk", [_user(text)])
        rows = [_row("cjk", "2026-11-01T10:00:00Z")]

        [snippet] = _result(_grep_tool(tmp_path, rows), grep="needle")["sessions"][0]["snippets"]

        assert snippet["text"].startswith("开头 NEEDLE 😀")
        assert snippet["text"].endswith("…")
        assert len(snippet["text"]) == 161
        assert snippet["text"][:-1] in text

    def test_whitespace_is_collapsed_in_snippets(self, tmp_path):
        _write_log(tmp_path, "ws", [_user("line one\n\n   NEEDLE\tline two")])
        rows = [_row("ws", "2026-11-01T10:00:00Z")]

        [snippet] = _result(_grep_tool(tmp_path, rows), grep="needle")["sessions"][0]["snippets"]

        assert snippet["text"] == "line one NEEDLE line two"

    def test_at_most_two_snippets_the_newest(self, tmp_path):
        _write_log(tmp_path, "many", [
            _user(f"needle {i}", ts=f"2026-11-01T10:0{i}:00+00:00") for i in range(5)])
        rows = [_row("many", "2026-11-01T10:05:00Z")]

        hit = _result(_grep_tool(tmp_path, rows), grep="needle")["sessions"][0]

        assert hit["match_count"] == 5
        assert [s["text"] for s in hit["snippets"]] == ["needle 3", "needle 4"]

    def test_default_limit_is_ten_and_the_overflow_is_spelled_out(self, tmp_path):
        rows = []
        for i in range(14):
            stem = f"s{i:02d}"
            _write_log(tmp_path, stem, [_user(f"needle in {stem}")])
            rows.append(_row(stem, f"2026-11-{i + 1:02d}T10:00:00Z"))

        result = _result(_grep_tool(tmp_path, rows), grep="needle")

        assert result["returned"] == 10
        assert result["matched"] == 14
        assert [s["session_uuid"] for s in result["sessions"]][:2] == ["s13", "s12"]
        assert result["more"] == "4 more sessions matched; narrow the term or add since"
        # The overflow line is the last thing the model reads.
        assert list(result)[-1] == "more"

    def test_limit_is_clamped_to_twenty_with_grep(self, tmp_path):
        rows = []
        for i in range(25):
            stem = f"s{i:02d}"
            _write_log(tmp_path, stem, [_user("needle")])
            rows.append(_row(stem, f"2026-11-{i + 1:02d}T10:00:00Z"))

        result = _result(_grep_tool(tmp_path, rows), grep="needle", limit=100)

        assert result["returned"] == 20
        assert result["more"].startswith("5 more sessions matched")

    def test_zero_matches_is_an_explicit_short_result(self, tmp_path):
        _write_log(tmp_path, "a", [_user("hello")])
        rows = [_row("a", "2026-11-01T10:00:00Z")]

        content = _grep_tool(tmp_path, rows).execute(grep="nothing-like-this").content
        result = json.loads(content)

        assert result["sessions"] == [] and result["matched"] == 0
        assert "nothing-like-this" in result["note"]
        assert len(content) < 200

    def test_since_and_grep_combine(self, tmp_path):
        _write_log(tmp_path, "old", [_user("needle")])
        _write_log(tmp_path, "new", [_user("needle")])
        rows = [_row("old", "2026-10-01T10:00:00Z"), _row("new", "2026-11-20T10:00:00Z")]

        result = _result(_grep_tool(tmp_path, rows), grep="needle",
                         since="2026-11-01T00:00:00Z")

        assert [s["session_uuid"] for s in result["sessions"]] == ["new"]

    def test_the_calling_session_is_excluded_unless_asked(self, tmp_path):
        _write_log(tmp_path, "current", [_user("needle here")])
        _write_log(tmp_path, "other", [_user("needle there")])
        rows = [_row("current", "2026-11-02T10:00:00Z"), _row("other", "2026-11-01T10:00:00Z")]
        tool = _grep_tool(tmp_path, rows, current="current")

        assert [s["session_uuid"] for s in _result(tool, grep="needle")["sessions"]] == ["other"]
        assert [s["session_uuid"] for s in _result(tool, grep="needle", include_self=True)[
            "sessions"]] == ["current", "other"]

    def test_worst_case_size_stays_within_its_budget(self, tmp_path):
        rows = []
        for i in range(30):
            stem = f"project-with-a-long-name_{i:08x}"
            long = ("说明" * 300 + " needle " + "細節" * 300)
            _write_log(tmp_path, stem, [_user(long), _reply(long), _user(long)])
            rows.append(_row(stem, f"2026-11-{i % 28 + 1:02d}T10:00:00.123456+00:00",
                             name="N" * 50))

        content = _grep_tool(tmp_path, rows).execute(grep="needle", limit=20).content
        result = json.loads(content)

        assert len(content) <= 6_500
        assert result["returned"] >= 5
        assert result["more"].startswith(f"{30 - result['returned']} more sessions matched")
        for session in result["sessions"]:
            assert len(session["snippets"]) == 2

    def test_a_session_whose_log_is_missing_is_skipped(self, tmp_path):
        _write_log(tmp_path, "real", [_user("needle")])
        rows = [_row("real", "2026-11-01T10:00:00Z"), _row("ghost", "2026-11-02T10:00:00Z"),
                _row("../escape", "2026-11-03T10:00:00Z")]

        result = _result(_grep_tool(tmp_path, rows), grep="needle")

        assert [s["session_uuid"] for s in result["sessions"]] == ["real"]

    @pytest.mark.parametrize("bad", ["", "   ", 7])
    def test_an_empty_or_non_string_term_is_an_error(self, tmp_path, bad):
        content = _grep_tool(tmp_path, []).execute(grep=bad).content
        assert content.startswith("Error:")

    def test_escaped_rows_still_match(self, tmp_path):
        # A log written with ensure_ascii (\\u escapes) and a term with a quote.
        sessions = tmp_path / "orbital" / "sessions"
        sessions.mkdir(parents=True)
        (sessions / "esc.jsonl").write_text(
            json.dumps(_user('华东 said "hi"'), ensure_ascii=True) + "\n", encoding="utf-8")
        rows = [_row("esc", "2026-11-01T10:00:00Z")]
        tool = _grep_tool(tmp_path, rows)

        assert _result(tool, grep="华东")["matched"] == 1
        assert _result(tool, grep='"hi"')["matched"] == 1

    def test_descriptions_point_from_list_to_read(self):
        list_tool, read_tool = session_tools(scope=_scope(lambda: []),
                                             current_session_id=None)
        assert "grep" in list_tool.parameters["properties"]
        assert "read_session" in list_tool.description
        assert "grep" in list_tool.description
        assert "management-agent" not in list_tool.description
        assert len(list_tool.description) < 500
        assert len(read_tool.description) < 400


class TestListSessionsFirstMessage:
    def test_plain_rows_carry_the_first_user_message(self, tmp_path):
        _write_log(tmp_path, "a", [
            {"role": "system", "source": "management", "content": "pointers"},
            {"role": "user", "source": "daemon", "_kind": "memory_record", "content": "[MEMORY]"},
            _user("<attached_files>\n- report.pdf (12 KB)\n</attached_files>\n\n"
                  "Summarise   the\nreport for the board"),
            _user("second message"),
        ])
        rows = [_row("a", "2026-11-01T10:00:00Z", name="New chat")]

        [row] = _result(_grep_tool(tmp_path, rows))["sessions"]

        assert row["first_message"] == "Summarise the report for the board"

    def test_first_message_is_cut_on_code_points(self, tmp_path):
        _write_log(tmp_path, "cn", [_user("华" * 150)])
        _write_log(tmp_path, "en", [_user("word " * 40)])
        rows = [_row("cn", "2026-11-02T10:00:00Z"), _row("en", "2026-11-01T10:00:00Z")]

        cn, en = _result(_grep_tool(tmp_path, rows))["sessions"]

        assert cn["first_message"] == "华" * 100 + "…"
        assert len(en["first_message"]) <= 101 and en["first_message"].endswith("…")

    def test_no_log_or_no_user_message_reads_as_none(self, tmp_path):
        _write_log(tmp_path, "agent-first", [_reply("Hi, I am Orbital")])
        rows = [_row("agent-first", "2026-11-02T10:00:00Z"),
                _row("imp_virtual", "2026-11-01T10:00:00Z")]

        rows_out = _result(_grep_tool(tmp_path, rows))["sessions"]

        assert [r["first_message"] for r in rows_out] == [None, None]

    def test_grep_rows_leave_it_out(self, tmp_path):
        _write_log(tmp_path, "a", [_user("needle")])
        rows = [_row("a", "2026-11-01T10:00:00Z")]

        [row] = _result(_grep_tool(tmp_path, rows), grep="needle")["sessions"]

        assert "first_message" not in row


class TestPinnedSessionsAreListedAndSearched:
    """Fact (a): a session whose seat a worker holds is an ordinary session
    log; the list includes it and grep finds the worker's reply."""

    def test_pinned_session_on_disk_is_listed_and_its_worker_reply_found(self, tmp_path):
        sessions = tmp_path / "orbital" / "sessions"
        sessions.mkdir(parents=True)
        stem = "pinned_0a1b2c3d"
        with (sessions / f"{stem}.jsonl").open("w", encoding="utf-8") as stream:
            stream.write(json.dumps({"role": "meta", "event": "session_start",
                                     "session_uuid": stem, "origin": "chat",
                                     "pinned_target": "claude-code"}) + "\n")
            stream.write(json.dumps(_user("find the flaky test", target="claude-code")) + "\n")
            stream.write(json.dumps(_worker_reply(
                "claude-code", "The flaky test is test_retry_backoff.")) + "\n")

        manager = _manager(tmp_path)
        listed = manager.list_sessions("project-1")
        assert [(r["session_uuid"], r["pinned_target"]) for r in listed] == [
            (stem, "claude-code")]

        tool, _read = session_tools(
            scope=_scope(lambda: manager.list_sessions("project-1"), tmp_path),
            current_session_id=None)
        hit = _result(tool, grep="backoff")["sessions"][0]
        assert hit["session_uuid"] == stem
        assert hit["snippets"][0]["by"] == "claude-code"
