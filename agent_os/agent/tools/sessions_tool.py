# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read-only tools for finding, searching and reading the user's conversations.

``list_sessions`` lists the conversations of every project, and the ones
outside any project (whoever held the chat: Orbital or a worker the user
pinned it to), and, with ``grep``, searches what the user and the agents said
in every one of them; ``read_session`` opens one. The manager registers both,
and the seat-holding worker gets the same two over Orbital's MCP endpoint
(``dispatch_tools``); ``session_tools`` builds them for both.

Which projects a caller covers is not decided here: both tools ask for a
``SearchScope`` on every call (``AgentManager.session_search_scope``).
"""

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
import re
import time
from typing import Any

from agent_os.agent.project_paths import SESSION_STEM_RE, ProjectPaths
from agent_os.agent.supervisor import strip_supervisor

from .base import Tool, ToolResult

logger = logging.getLogger(__name__)

_MAX_CONTENT_CHARS = 4_000
_LIST_FIELDS = (
    "session_id",
    "session_uuid",
    "name",
    "project",
    "project_id",
    "agent",
    "origin",
    "status",
    "last_activity_at",
)
#: ``project`` of a conversation that belongs to no project. The chat's search
#: line knows it by this text (web/src/utils/sessionTools.ts).
NO_PROJECT = "(no project)"
#: ``project`` argument: the calling chat's own project.
_CURRENT = "current"
_MESSAGE_FIELDS = ("role", "source", "timestamp", "content")
_TOOL_MESSAGE_FIELDS = ("tool_call_id", "tool_calls")

# list_sessions(grep=...): a search result is read by the model on every call,
# so it is shaped for size. 160-character snippets centred on the hit, the 2
# newest per session, 10 sessions by default and 20 at most; and the whole
# result stays within _GREP_BUDGET characters (sessions past it are counted
# in the overflow line, never silently dropped).
_GREP_DEFAULT_LIMIT = 10
_GREP_MAX_LIMIT = 20
_SNIPPET_CHARS = 160
_SNIPPETS_PER_SESSION = 2
_GREP_BUDGET = 6_500
_FIRST_MESSAGE_CHARS = 100
# The first user message is normally the log's second line; a log that has
# none near its head (an agent-first onboarding) reads as None, not a scan.
_FIRST_MESSAGE_MAX_LINES = 200
# Logs are searched newest first and for at most this long; what was left out
# is said in the result.
_GREP_SECONDS = 20.0
_ELLIPSIS = "…"
# A worker's reply as the terminal row spells it, for rows written before
# ``_meta.reply`` existed: "[Sub-agent] <handle> completed. Summary: <reply>.
# Transcript: …" (lifecycle_observer.on_completed / on_continued).
_TERMINAL_RE = re.compile(
    r"^\[Sub-agent\] (\S+) (?:completed|continued)\. Summary: (.*?)(?:\. Transcript: .*)?\Z",
    re.DOTALL,
)
_REPLY_KINDS = frozenset({"completed", "continued"})


def _compact_json(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _bounded_int(value: Any, *, default: int, minimum: int, maximum: int | None) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError("expected an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("expected an integer") from exc
    if parsed < minimum:
        parsed = minimum
    if maximum is not None and parsed > maximum:
        parsed = maximum
    return parsed


def _parse_iso_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        return None


@dataclass(frozen=True)
class SearchProject:
    """One project whose conversations a caller may search."""

    project_id: str
    name: str
    workspace: str
    #: The manager's authoritative list (no Memory session, no worker threads).
    list_sessions: Callable[[], list[dict]]
    #: Write an imported conversation's transcript, as opening it in the app does.
    open_imported: Callable[[str], Any] | None = None
    #: The rows opening an imported conversation would write, writing nothing;
    #: None when nothing is behind the id any more.
    read_imported: Callable[[str], list[dict] | None] | None = None


@dataclass(frozen=True)
class SearchScope:
    """What one caller may search, decided at the moment of the call."""

    projects: tuple[SearchProject, ...]
    #: The calling chat's own project.
    current_id: str
    #: Why the scope is less than every project; None when it is not.
    limited: str | None = None

    def named(self, value: Any) -> list[SearchProject] | str:
        """The projects ``value`` (an id, a name, "current") means, or an
        error text. Two projects may share a name."""
        if not isinstance(value, str) or not value.strip():
            return "Error: project must be a project's name or id"
        want = value.strip()
        by_id = [p for p in self.projects if p.project_id == want]
        if by_id:
            return by_id
        folded = want.casefold()
        if folded == _CURRENT:
            return [p for p in self.projects if p.project_id == self.current_id]
        found = [p for p in self.projects if p.name.casefold() == folded]
        if found:
            return found
        if self.limited:
            return f"Error: {json.dumps(want, ensure_ascii=False)} cannot be searched. {self.limited}"
        names = [p.name for p in self.projects]
        listed = ", ".join(names[:_NAMES_IN_ERROR])
        if len(names) > _NAMES_IN_ERROR:
            listed += f", and {len(names) - _NAMES_IN_ERROR} more"
        return f"Error: no project {json.dumps(want, ensure_ascii=False)}. Projects: {listed}"


_NAMES_IN_ERROR = 40


def _row_identity(row: dict) -> tuple[str, str, str]:
    return (str(row.get("session_id") or ""), str(row.get("session_uuid") or ""),
            str(row.get("project_id") or ""))


def _agent_of(row: dict) -> str:
    """Who holds the chat: the imported or pinned agent, else Orbital's own."""
    imported = row.get("imported")
    agent = imported.get("agent") if isinstance(imported, dict) else None
    return agent or row.get("pinned_target") or "orbital"


def _list_row(source: dict, project: SearchProject) -> dict:
    return {field: source.get(field) for field in _LIST_FIELDS} | {
        "project": project.name, "project_id": project.project_id,
        "agent": _agent_of(source)}


class ListSessionsTool(Tool):
    """List (and, with ``grep``, search) the conversations of every project in
    the caller's scope, using the manager's authoritative view."""

    def __init__(self, *, scope: Callable[[], SearchScope],
                 current_session_id: str | None):
        self._scope = scope
        self._current_session_id = current_session_id
        self.name = "list_sessions"
        # The same words for every caller, a narrower scope included: the tool
        # list is part of the cached prefix, and a result says when it covered
        # less.
        self.description = (
            "List the user's conversations in all projects and outside any, "
            "whoever held the chat (Orbital or a pinned agent), each with its "
            "project and first user message; project narrows to one. With grep, "
            "returns only those whose conversation (what the user and the agents "
            "said, not tool output) contains the text, with match_count and the "
            "newest snippets; open one with read_session and the same grep. The "
            "calling session is excluded unless include_self is true."
        )
        self.parameters = {
            "type": "object",
            "properties": {
                "grep": {
                    "type": "string",
                    "description": (
                        "Optional case-insensitive literal text to find in every "
                        "session's conversation."
                    ),
                },
                "project": {
                    "type": "string",
                    "description": (
                        "Optional: only this project, by name or id; \"current\" is "
                        "this chat's own."
                    ),
                },
                "since": {
                    "type": "string",
                    "description": "Optional ISO-8601 lower bound for last activity.",
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        "Maximum rows to return (default 20, clamped 1..100; "
                        "with grep default 10, clamped 1..20)."
                    ),
                    "default": 20,
                },
                "sort": {
                    "type": "string",
                    "enum": ["last_activity", "name"],
                    "default": "last_activity",
                },
                "include_self": {
                    "type": "boolean",
                    "default": False,
                },
            },
            "additionalProperties": False,
        }

    def execute(self, **arguments) -> ToolResult:
        try:
            grep = arguments.get("grep")
            if grep is not None and (not isinstance(grep, str) or not grep.strip()):
                return ToolResult(content="Error: grep must be a non-empty string")
            if grep is None:
                limit = _bounded_int(
                    arguments.get("limit"), default=20, minimum=1, maximum=100
                )
            else:
                limit = _bounded_int(
                    arguments.get("limit"), default=_GREP_DEFAULT_LIMIT,
                    minimum=1, maximum=_GREP_MAX_LIMIT,
                )
            sort = arguments.get("sort", "last_activity")
            if sort not in {"last_activity", "name"}:
                return ToolResult(content="Error: sort must be 'last_activity' or 'name'")
            include_self = arguments.get("include_self", False)
            if not isinstance(include_self, bool):
                return ToolResult(content="Error: include_self must be a boolean")

            since = None
            if arguments.get("since") is not None:
                since = _parse_iso_timestamp(arguments["since"])
                if since is None:
                    return ToolResult(content="Error: since must be a valid ISO-8601 timestamp")

            scope = self._scope()
            projects = list(scope.projects)
            if arguments.get("project") is not None:
                named = scope.named(arguments["project"])
                if isinstance(named, str):
                    return ToolResult(content=named)
                projects = named

            rows = []
            for project in projects:
                own = project.project_id == scope.current_id
                for source_row in _sessions_of(project, quiet=len(projects) > 1):
                    if own and not include_self and self._current_session_id and (
                        source_row.get("session_id") == self._current_session_id
                        or source_row.get("session_uuid") == self._current_session_id
                    ):
                        continue
                    activity = _parse_iso_timestamp(source_row.get("last_activity_at"))
                    if since is not None and (activity is None or activity < since):
                        continue
                    rows.append(_list_row(source_row, project))

            if sort == "name" and grep is None:
                rows.sort(key=lambda row: (
                    row.get("name") is None,
                    str(row.get("name") or "").casefold(),
                    *_row_identity(row),
                ))
            else:
                # Stable two-stage sort keeps equal timestamps deterministic by
                # identity while placing null/invalid timestamps last. A search
                # is always newest activity first.
                rows.sort(key=_row_identity)
                oldest = datetime.min.replace(tzinfo=timezone.utc)
                rows.sort(
                    key=lambda row: _parse_iso_timestamp(row.get("last_activity_at")) or oldest,
                    reverse=True,
                )

            logs = {p.project_id: _SessionLogs(p.workspace) for p in projects}
            limits = {"scope": scope.limited} if scope.limited else {}
            if grep is not None:
                return ToolResult(content=_search(
                    rows, logs, grep, limit, limits,
                    {p.project_id: p.read_imported for p in projects}))

            total = len(rows)
            returned = rows[:limit]
            for row in returned:
                # Bounded read: stops at the first user message (spec: cheap,
                # deterministic, nothing stored).
                path = logs[row["project_id"]].path(row.get("session_uuid"))
                row["first_message"] = _first_user_message(path) if path else None
            return ToolResult(content=_compact_json({
                "sessions": returned,
                "total_available": total,
                "returned": len(returned),
                **limits,
            }))
        except Exception as exc:
            return ToolResult(content=f"Error: unable to list sessions: {exc}")


def _sessions_of(project: SearchProject, *, quiet: bool) -> list[dict]:
    """The project's rows. One folder that cannot be read must not cost the
    search every other project (``quiet``); asked for alone, it is an error."""
    try:
        return [row for row in project.list_sessions() if isinstance(row, dict)]
    except Exception:
        if not quiet:
            raise
        logger.warning("session search: skipping project %s", project.project_id,
                       exc_info=True)
        return []


def _search(rows: list[dict], logs: dict[str, "_SessionLogs"], grep: str, limit: int,
            limits: dict,
            read_imported: dict[str, Callable[[str], list[dict] | None] | None]) -> str:
    """``rows`` (newest first) whose conversation contains ``grep``.

    An imported conversation nobody has opened has no Orbital log: it is read
    from its agent's own file, after every log, because those files can be
    hundreds of MB and must not use up the time the logs need."""
    needle = grep.casefold()
    deadline = time.monotonic() + _GREP_SECONDS
    hits: list[tuple[int, dict]] = []
    searched = unopened = left = 0
    with_log: list[tuple[int, dict, str | None]] = []
    native: list[tuple[int, dict, str | None]] = []
    for index, row in enumerate(rows):
        path = logs[row["project_id"]].path(row.get("session_uuid"))
        if path is not None:
            with_log.append((index, row, path))
        elif row.get("origin") == "imported":
            native.append((index, row, None))
        # else: deleted since it was listed
    work = with_log + native
    for done, (index, row, path) in enumerate(work):
        if time.monotonic() > deadline:
            left = len(work) - done
            break
        if path is not None:
            try:
                count, newest = _scan_conversation(path, needle)
            except OSError:
                continue  # deleted since it was listed
        else:
            records = _imported_rows(read_imported.get(row["project_id"]), row)
            if records is None:
                unopened += 1
                continue
            count, newest = _scan_records(records, needle)
        searched += 1
        if count:
            hits.append((index, {
                **row,
                "match_count": count,
                "snippets": [_snippet(by, stamp, text, needle)
                             for by, stamp, text in newest],
            }))
    matched = [row for _index, row in sorted(hits, key=lambda hit: hit[0])]
    if unopened:
        limits = {**limits, "imported_not_searched": unopened}
    unread = (f"{left} session{'s' if left != 1 else ''} not searched (time "
              f"limit); add since or project") if left else ""
    if not matched:
        note = (f"No conversation in the {searched} sessions searched "
                f"contains {json.dumps(grep, ensure_ascii=False)}.")
        return _compact_json({
            "sessions": [],
            "matched": 0,
            "searched": searched,
            **limits,
            "note": f"{note} {unread}." if unread else note,
        })

    def render(returned: list[dict]) -> str:
        result = {
            "sessions": returned,
            "matched": len(matched),
            "returned": len(returned),
            **limits,
        }
        rest = len(matched) - len(returned)
        more = [f"{rest} more session{'s' if rest != 1 else ''} "
                f"matched; narrow the term or add since"] if rest > 0 else []
        if unread:
            more.append(unread)
        if more:
            # Last, so it is the final thing the model reads.
            result["more"] = ". ".join(more)
        return _compact_json(result)

    returned = matched[:limit]
    content = render(returned)
    while len(content) > _GREP_BUDGET and len(returned) > 1:
        returned = returned[:-1]
        content = render(returned)
    return content


def _imported_rows(read: Callable[[str], list[dict] | None] | None,
                   row: dict) -> list[dict] | None:
    """An unopened imported conversation's rows, or None when they cannot be
    read. One agent's broken file must not cost the search the others."""
    if read is None:
        return None
    try:
        return read(row["session_uuid"])
    except Exception:
        logger.warning("session search: cannot read imported session %s",
                       row.get("session_uuid"), exc_info=True)
        return None


class _SessionLogs:
    """Where a listed session's log lives, under the same containment rules
    read_session enforces (the project's own orbital/sessions, no symlink
    out, never a fanout worker thread)."""

    def __init__(self, workspace: str):
        self._workspace = os.path.realpath(workspace)
        self._paths = ProjectPaths(workspace)
        # The trusted sessions folder, worked out once per instance. The tools
        # make one per call, so a search of thousands of logs does not resolve
        # the same two folders for each.
        self._root: str | None = None
        self._root_checked = False

    def _sessions_root(self) -> str | None:
        if self._root_checked:
            return self._root
        self._root_checked = True
        orbital_root = os.path.realpath(self._paths.orbital_dir)
        sessions_root = os.path.realpath(self._paths.sessions_dir)
        try:
            trusted = (
                orbital_root != self._workspace
                and os.path.commonpath((self._workspace, orbital_root))
                == self._workspace
                and sessions_root != orbital_root
                and os.path.commonpath((orbital_root, sessions_root))
                == orbital_root
            )
        except ValueError:
            trusted = False
        self._root = sessions_root if trusted else None
        return self._root

    def resolve(self, stem: Any) -> tuple[str | None, str | None]:
        """``(path, None)`` for a readable log, else ``(None, error text)``."""
        if not isinstance(stem, str) or ".." in stem or not SESSION_STEM_RE.fullmatch(stem):
            return None, "Error: invalid session_uuid"
        sessions_root = self._sessions_root()
        if sessions_root is None:
            return None, "Error: session directory is outside its project"

        path = os.path.realpath(self._paths.session_file(stem))
        try:
            contained = os.path.commonpath((sessions_root, path)) == sessions_root
        except ValueError:
            contained = False
        if not contained:
            return None, "Error: session path is outside its project"
        from agent_os.daemon_v2.native_worker import is_worker_session_stem
        resolved_name = os.path.basename(path)
        if not resolved_name.endswith(".jsonl"):
            return None, "Error: session is not available"
        resolved_stem = resolved_name[:-6]
        if is_worker_session_stem(stem) or is_worker_session_stem(resolved_stem):
            return None, "Error: session is not available"
        if not os.path.isfile(path):
            return None, "Error: session log not found"
        return path, None

    def path(self, stem: Any) -> str | None:
        return self.resolve(stem)[0]


def _plain_text(content: Any) -> str:
    """The words of a message: a string, or the text parts of multimodal
    content (never an image URL or other cell)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for cell in content:
            if isinstance(cell, str):
                parts.append(cell)
            elif isinstance(cell, dict) and isinstance(cell.get("text"), str):
                parts.append(cell["text"])
        return "\n".join(parts)
    return ""


def conversation_text(record: dict) -> tuple[str, str] | None:
    """``(who, text)`` when a log row is something the user or an agent said,
    else None. The rule list_sessions(grep) searches by:

    * a ``user`` row the user wrote (a pinned send included) — not a daemon
      ``user`` row (memory reminder, memory task, worker-result notice);
    * an ``assistant`` row's text — its ``content`` only, never its
      ``tool_calls`` arguments;
    * a worker's reply: the ``sub_agent_terminal`` row of a completed or
      continued task (``_meta.reply``; imported transcripts use the same row),
      without the daemon's wrapper (transcript path, steering guidance).

    Never: ``tool`` rows (tool output), ``meta`` records, bookkeeping rows
    (any ``_kind``: memory record/tidy, ask cards, worker-result notices),
    dispatch acks, error/stop terminals and other system notices.
    """
    if record.get("_kind") is not None:
        return None
    role = record.get("role")
    if role == "user":
        if record.get("source") == "daemon":
            return None
        text = strip_supervisor(_plain_text(record.get("content")))
        return ("user", text) if text.strip() else None
    if role == "assistant":
        text = _plain_text(record.get("content"))
        return (str(record.get("source") or "assistant"), text) if text.strip() else None
    if role == "system":
        meta = record.get("_meta")
        if not isinstance(meta, dict) or meta.get("event") != "sub_agent_terminal":
            return None
        if meta.get("kind") not in _REPLY_KINDS:
            return None
        handle = meta.get("handle")
        reply = meta.get("reply")
        parsed = _TERMINAL_RE.match(str(meta.get("display_content") or record.get("content") or ""))
        if not isinstance(reply, str):
            reply = parsed.group(2) if parsed else ""
        if not isinstance(handle, str) or not handle:
            handle = parsed.group(1) if parsed else "worker"
        return (handle, reply) if reply.strip() else None
    return None


#: How a tool-output row begins on disk (``Session.append_tool_result``).
_TOOL_ROW = b'{"role": "tool"'


def _scan_conversation(path: str, needle: str) -> tuple[int, list[tuple[str, str, str]]]:
    """``(matching messages, the newest _SNIPPETS_PER_SESSION as (who,
    timestamp, text))`` for one log, parsed as read_session parses it. Tool
    output, most of a log's bytes and never searched, is passed over unparsed.
    (A raw search for the term before json.loads was measured, 2026-12-24: to
    miss nothing it costs more than parsing the rest, so there is none.)"""
    with open(path, "rb") as stream:
        return _scan_records(
            (record for raw in stream if not raw.startswith(_TOOL_ROW)
             and (record := _parse_row(raw.decode("utf-8", "replace"))) is not None),
            needle)


def _scan_records(records: Iterable[dict], needle: str) -> tuple[int, list[tuple[str, str, str]]]:
    """``_scan_conversation`` over rows already in hand."""
    count = 0
    newest: deque = deque(maxlen=_SNIPPETS_PER_SESSION)
    for record in records:
        said = conversation_text(record)
        if said is None or needle not in said[1].casefold():
            continue
        count += 1
        newest.append((said[0], record.get("timestamp"), said[1]))
    return count, list(newest)


def _find_folded(text: str, needle: str) -> tuple[int, int] | None:
    """Code-point span in ``text`` of the first case-insensitive hit of the
    casefolded ``needle`` (casefold can change a character's length)."""
    owners: list[int] = []
    folded: list[str] = []
    for index, ch in enumerate(text):
        f = ch.casefold()
        folded.append(f)
        owners.extend([index] * len(f))
    pos = "".join(folded).find(needle)
    if pos < 0 or not needle:
        return None
    return owners[pos], owners[pos + len(needle) - 1] + 1


def _window(text: str, start: int, end: int) -> str:
    """About _SNIPPET_CHARS code points of ``text`` centred on [start, end)."""
    size = _SNIPPET_CHARS
    if len(text) <= size:
        return text
    if end - start >= size:
        lo = start
    else:
        lo = max(0, start - (size - (end - start)) // 2)
    hi = min(len(text), lo + size)
    lo = max(0, hi - size)
    return (_ELLIPSIS if lo > 0 else "") + text[lo:hi] + (_ELLIPSIS if hi < len(text) else "")


def _short_stamp(value: Any) -> Any:
    parsed = _parse_iso_timestamp(value)
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ") if parsed is not None else value


def _snippet(who: str, stamp: Any, text: str, needle: str) -> dict:
    collapsed = " ".join(text.split())
    span = _find_folded(collapsed, needle)
    if span is not None:
        body = _window(collapsed, *span)
    else:
        # The term spans whitespace the collapse changed: cut the original.
        span = _find_folded(text, needle) or (0, 0)
        body = _window(text, *span)
        prefix = _ELLIPSIS if body.startswith(_ELLIPSIS) else ""
        suffix = _ELLIPSIS if body.endswith(_ELLIPSIS) and len(body) > 1 else ""
        body = prefix + " ".join(body.strip(_ELLIPSIS).split()) + suffix
    return {"by": who, "timestamp": _short_stamp(stamp), "text": body}


def _first_user_message(path: str) -> str | None:
    """The session's first user message, machine prefixes stripped and
    whitespace collapsed, cut to _FIRST_MESSAGE_CHARS code points. Reads only
    up to that message."""
    from agent_os.agent.session import _QUOTES_HEADING, _strip_machine_prefixes
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as stream:
            for line_no, raw in enumerate(stream):
                if line_no >= _FIRST_MESSAGE_MAX_LINES:
                    return None
                if '"user"' not in raw:
                    continue
                try:
                    record = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if not isinstance(record, dict) or record.get("role") != "user":
                    continue
                said = conversation_text(record)
                if said is None:
                    continue
                text, fallback = _strip_machine_prefixes(said[1])
                text = text.split("\n" + _QUOTES_HEADING, 1)[0]
                text = " ".join(text.split()) or (fallback or "")
                if not text:
                    continue
                if len(text) > _FIRST_MESSAGE_CHARS:
                    text = text[:_FIRST_MESSAGE_CHARS].rstrip() + _ELLIPSIS
                return text
    except OSError:
        return None
    return None


def _content_contains(content: Any, needle: str) -> bool:
    if isinstance(content, str):
        return needle in content.casefold()
    if isinstance(content, list):
        return any(_content_contains(cell, needle) for cell in content)
    if isinstance(content, dict):
        return any(_content_contains(cell, needle) for cell in content.values())
    return False


def _truncate_content(content: Any) -> Any:
    if isinstance(content, str) and len(content) > _MAX_CONTENT_CHARS:
        marker = f"...[TRUNCATED — original {len(content)} chars]"
        return content[:_MAX_CONTENT_CHARS - len(marker)] + marker
    if isinstance(content, list):
        return [_truncate_content(cell) for cell in content]
    if isinstance(content, dict):
        return {key: _truncate_content(value) for key, value in content.items()}
    return content


def _parse_row(raw: str) -> dict | None:
    """A log line as a message row; None for a blank, broken or meta one."""
    if not raw.strip():
        return None
    try:
        record = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(record, dict) or record.get("role") == "meta":
        return None
    return record


def _iter_messages(path: str, needle: str | None,
                   since: datetime | None = None) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8", errors="replace") as stream:
        for raw in stream:
            record = _parse_row(raw)
            if record is None:
                continue
            if since is not None:
                # A row with no readable timestamp cannot be shown to be
                # recent, so a `since` read leaves it out.
                stamp = _parse_iso_timestamp(record.get("timestamp"))
                if stamp is None or stamp < since:
                    continue
            if needle is not None and not _content_contains(record.get("content"), needle):
                continue
            yield record


def _compact_message(record: dict) -> dict:
    message = {field: record.get(field) for field in _MESSAGE_FIELDS}
    message["content"] = _truncate_content(message["content"])
    for field in _TOOL_MESSAGE_FIELDS:
        if field in record:
            message[field] = _truncate_content(record[field])
    return message


class ReadSessionTool(Tool):
    """Read parsed messages from one conversation in the caller's scope."""

    def __init__(self, *, scope: Callable[[], SearchScope]):
        self._scope = scope
        self.name = "read_session"
        self.description = (
            "Read messages from a conversation in any project, using the "
            "session_uuid and project_id returned by list_sessions. grep keeps "
            "only messages containing the text (tool output included). Meta "
            "records are excluded."
        )
        self.parameters = {
            "type": "object",
            "properties": {
                "session_uuid": {
                    "type": "string",
                    "description": "Canonical session UUID/stem returned by list_sessions.",
                },
                "project_id": {
                    "type": "string",
                    "description": (
                        "The row's project_id. Left out, this chat's own project is "
                        "looked in first, then the others."
                    ),
                },
                "offset": {
                    "type": "integer",
                    "description": "Messages skipped from the newest end (default 0).",
                    "default": 0,
                    "minimum": 0,
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum messages (default 100, clamped 1..200).",
                    "default": 100,
                },
                "grep": {
                    "type": "string",
                    "description": "Optional case-insensitive literal content filter.",
                },
                "since": {
                    "type": "string",
                    "description": (
                        "Optional ISO-8601 lower bound: only messages at or "
                        "after this time (messages without a timestamp are "
                        "left out)."
                    ),
                },
            },
            "required": ["session_uuid"],
            "additionalProperties": False,
        }

    def execute(self, **arguments) -> ToolResult:
        try:
            stem = arguments.get("session_uuid")
            if (
                not isinstance(stem, str)
                or ".." in stem
                or not SESSION_STEM_RE.fullmatch(stem)
            ):
                return ToolResult(content="Error: invalid session_uuid")

            raw_offset = arguments.get("offset", 0)
            if isinstance(raw_offset, bool):
                return ToolResult(content="Error: offset must be a non-negative integer")
            try:
                offset = int(raw_offset)
            except (TypeError, ValueError):
                return ToolResult(content="Error: offset must be a non-negative integer")
            if offset < 0:
                return ToolResult(content="Error: offset must be a non-negative integer")
            limit = _bounded_int(
                arguments.get("limit"), default=100, minimum=1, maximum=200
            )
            grep = arguments.get("grep")
            if grep is not None and not isinstance(grep, str):
                return ToolResult(content="Error: grep must be a string")
            needle = grep.casefold() if grep is not None else None
            since = None
            if arguments.get("since") is not None:
                since = _parse_iso_timestamp(arguments["since"])
                if since is None:
                    return ToolResult(content="Error: since must be a valid ISO-8601 timestamp")

            found = self._find(stem, arguments.get("project_id"))
            if isinstance(found, str):
                return ToolResult(content=found)
            row, path = found

            # Pass one counts matches; pass two retains only the requested page,
            # keeping memory bounded by the clamped page size even for large logs.
            total = sum(1 for _ in _iter_messages(path, needle, since))
            end = max(0, total - offset)
            start = max(0, end - limit)
            messages = []
            if end > start:
                for index, record in enumerate(_iter_messages(path, needle, since)):
                    if index < start:
                        continue
                    if index >= end:
                        break
                    messages.append(_compact_message(record))

            response = {
                **{field: row[field] for field in _READ_FIELDS},
                "messages": messages,
                "total_matches": total,
                "returned": len(messages),
                "offset": offset,
            }
            if total > offset + len(messages):
                response["next_offset"] = offset + len(messages)
            return ToolResult(content=_compact_json(response))
        except Exception as exc:
            return ToolResult(content=f"Error: unable to read session: {exc}")

    def _find(self, stem: str, project: Any) -> tuple[dict, str] | str:
        """``(its list row, its log's path)``, or an error text. A stem is not
        unique across projects (an imported conversation keeps its id in every
        project that lists it), so one that two other projects hold is never
        guessed at."""
        scope = self._scope()
        if project is not None:
            named = scope.named(project)
            if isinstance(named, str):
                return named
            groups = [named]
        else:
            groups = [[p for p in scope.projects if p.project_id == scope.current_id],
                      [p for p in scope.projects if p.project_id != scope.current_id]]
        for group in groups:
            hits = [hit for p in group if (hit := _listed(p, stem)) is not None]
            if len(hits) > 1:
                where = ", ".join(f"{row['project']} ({row['project_id']})" for _p, row in hits)
                return ("Error: more than one project has this session; pass "
                        f"project_id. It is in: {where}")
            if hits:
                found, row = hits[0]
                path, error = _SessionLogs(found.workspace).resolve(stem)
                if path is None and row["origin"] == "imported" and found.open_imported:
                    found.open_imported(stem)
                    path, error = _SessionLogs(found.workspace).resolve(stem)
                return error if path is None else (row, path)
        return "Error: session is not available" + (f". {scope.limited}" if scope.limited else "")


#: The head of a read_session result: which conversation it is.
_READ_FIELDS = ("session_uuid", "session_id", "name", "project", "project_id", "agent")


def _listed(project: SearchProject, stem: str) -> tuple[SearchProject, dict] | None:
    """The project's list row for ``stem``. The list is what authorizes a read
    (never a file name); it is asked only where the log exists or could."""
    from agent_os.onboarding.session_import import is_imported_session_id
    if not is_imported_session_id(stem) and _SessionLogs(project.workspace).path(stem) is None:
        return None
    for source in _sessions_of(project, quiet=True):
        if source.get("session_uuid") == stem:
            return project, _list_row(source, project)
    return None


def session_tools(*, scope: Callable[[], SearchScope],
                  current_session_id: str | None) -> tuple[ListSessionsTool, ReadSessionTool]:
    """The two session tools for one caller: the manager's registry and the
    seat-holding worker's MCP endpoint both build them here, so both get the
    same parameters and the same output."""
    return (
        ListSessionsTool(scope=scope, current_session_id=current_session_id),
        ReadSessionTool(scope=scope),
    )
