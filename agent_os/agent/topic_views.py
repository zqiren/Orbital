# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""What an agent is shown of a project that uses topics (``topics``).

At the start: the working rules and the user's rules in full (agents Orbital
only passes messages to; Orbital's own agent has its rules in its system
prompt), the index, and the headlines of the current status. While the old
DECISIONS / LESSONS files still hold notes that are not sorted, today's view
of those files comes along.

Later: only what changed in the rules or the index, in front of the next
message, so the start of the conversation keeps its cached bytes. Nothing is
sent again in case an agent shortened its own conversation (spec 229): the
start asks it to keep the paths.

All sizes here are limits on what is shown, never on what is kept.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time

from agent_os.agent import memory_entries, topics
from agent_os.agent.project_paths import ProjectPaths
from agent_os.utils.text_io import read_text_lenient

logger = logging.getLogger(__name__)

NOW_TOKENS = 1000
#: While old files are not sorted yet, status is shown as before.
NOW_TOKENS_UNSORTED = 2000
OLD_FILE_TOKENS = 2000
KEEP_VIEWS_DAYS = 60

#: How every block Orbital puts ahead of a worker's message starts.
BLOCK_START = "Project memory (from Orbital)"
HEADER = "Project memory (from Orbital), as of now. The files on disk are the current version."
ONE_MEMORY = ("It is the one memory of this project, shared by every agent that works in it. Do not keep "
              "notes about the project anywhere else: no other agent would see them.")
HOW = ("Open a topic's list before you act when its line matches what you are about to do, then open "
       "the notes in that list that bear on the work. When a list names further lists, open the one "
       "whose line matches too. Each note is one file in the topic's folder. "
       "When no line fits what you are about to do, search the note files under the topics folder with "
       "grep, leaving out `history/` and the files whose names start with `_`. "
       "Check the lines again whenever the work changes direction, not only now. Rules the user set "
       "for one kind of work stand first in a topic's list, uncut.")
#: Behind rules that left the list: a clean-up may have moved them.
MOVED_RULES = "A rule moved from here to the top of a topic's list still applies to that kind of work."
FOOTER = "--- end of project memory ---"
CHANGED_HEADER = "Project memory (from Orbital): what changed since it was last sent here."
MOVED_HEADER = (
    "Project memory (from Orbital). This project now keeps its lasting notes in topic folders. "
    "Earlier instructions in this conversation that name DECISIONS.md or LESSONS.md as the place "
    "to read or write decisions and lessons no longer apply: read the index below, and do not "
    "write to those two files.")

KEEP = ("If this conversation is summarized, keep the file paths named in this block's headings, "
        "so the rules and the index can be opened again.")
#: Behind ``KEEP`` when the working rules hold that section (``topic_record``).
KEEP_RECORDING = 'Keep the "Recording" rules too.'
WORKING_RULES = "Working rules"

PROJECT_RULES = "The user's rules for this project"


def rule_text(path: str) -> str:
    """One of the user's rule files as every agent is shown it: whole."""
    return (read_text_lenient(path) or "").strip() if path else ""


def rules(workspace: str, preferences_path: str = "", user_memory_path: str = "") -> dict[str, str]:
    """The user's own rules, whole: ``file -> text``."""
    paths = ProjectPaths(workspace)
    out: dict[str, str] = {}
    for label, path in (
        ("The user's preferences in every project", preferences_path),
        ("What the user has said about themselves", user_memory_path),
        ("This project's goals", paths.project_goals),
        (PROJECT_RULES, paths.user_directives),
    ):
        text = rule_text(path)
        if text:
            out[f"{label} [{topics.shown_path(path)}]"] = text
    return out


def unsorted_files(workspace: str) -> list[str]:
    """The old files that still hold notes."""
    from agent_os.agent import topic_move
    return [f for f in topics._OLD_FILES if topic_move.old_notes(workspace, f)]


def _other_agents(workspace: str, handle: str) -> list[str]:
    """One line per agent that keeps notes of its own here, until they are
    merged, and one for the project's instruction files."""
    from agent_os.agent import agent_notes, topic_import
    out: list[str] = []
    try:
        found = agent_notes.find(workspace)
        kept = topic_import.sources(workspace)
    except Exception:  # noqa: BLE001 — the rest of the view still goes out
        logger.warning("other agents' notes not listed for %s", workspace, exc_info=True)
        return out
    merged = topics.read_state(workspace).get("merged") or {}
    for f in kept:
        # Its notebook is not named to an agent anywhere else.
        if agent_notes._is_own(f.owner, handle) and not topic_import._is_notebook(f.path):
            continue
        if (merged.get(f.path) or {}).get("done"):
            continue
        path = f.path if os.path.isabs(f.path) else os.path.join(workspace, f.path)
        whose = f"{f.agent}'s own notes" if f.agent else "Notes"
        out.append(f"- {whose} on this project, not part of the topics; search them by keyword "
                   f"→ `{topics.shown_path(path)}`")
    if found.instructions:
        names = ", ".join(f"`{topics.shown_path(os.path.join(workspace, n.path))}`" for n in found.instructions)
        out.append(f"- Instructions the user keeps for agents → {names}")
    return out


def index_lines(workspace: str, handle: str = "") -> list[str]:
    """The index with full paths (``start_text`` shortens the topic lines): the
    key files and the topic lines, which are cut only past their limit
    (``topics._within_limit``). A file that is not valid text is not rewritten,
    so its topic lines are built here and of the rest only what can be read is
    shown."""
    path = topics.index_path(workspace)
    page = topics.parse_page(topics._read_bytes(path), "INDEX", path)
    key, region = topics.split_index(memory_entries.strip_format_header(page.text))
    key_lines = [ln.rstrip() for ln in key.split("\n") if ln.strip() and ln.strip() != "# INDEX"]
    if not page.writable:
        with topics.lock(workspace):
            region = topics.build_region(workspace, region)
        key_lines = [ln for ln in key_lines if "\ufffd" not in ln and "\0" not in ln]
    others = _other_agents(workspace, handle)
    lines = [*key_lines, *(ln for ln in region if ln.strip())]
    if others:
        lines += ["### Kept elsewhere", *others]
    return [topics.absolute(ln, workspace) for ln in lines]


def collect(workspace: str, handle: str = "", *, preferences_path: str = "",
            user_memory_path: str = "", with_rules: bool = True,
            old_view=None) -> dict:
    """Everything shown at the start, in parts that can be compared later.
    ``old_view(key, text, path)`` renders an unsorted old file."""
    paths = ProjectPaths(workspace)
    old: dict[str, str] = {}
    for name in unsorted_files(workspace):
        path = os.path.join(paths.orbital_dir, name)
        key = memory_entries._BASENAME_TO_KEY[name]
        text = read_text_lenient(path)
        view = old_view(key, text) if old_view else \
            memory_entries.newest_view(text, key, OLD_FILE_TOKENS, topics.shown_path(path))
        if view:
            old[topics.shown_path(path)] = view
    budget = NOW_TOKENS_UNSORTED if old else NOW_TOKENS
    now = memory_entries.newest_view(
        read_text_lenient(paths.project_state), "state", budget,
        topics.shown_path(paths.project_state))
    return {
        "rules": rules(workspace, preferences_path, user_memory_path) if with_rules else {},
        "now": topics.absolute(now, workspace) if now else "",
        "index": index_lines(workspace, handle),
        "old": old,
    }


def working_lead(text: str, known: str = "") -> list[str]:
    """What a block says of the working rules (``render_sub_agent_prompt``)
    to a worker that holds ``known``: nothing when they are the same, the
    keep sentence and the rules when it holds none."""
    if not text or text == known:
        return []
    if known:
        return [f"[{WORKING_RULES}] now read, in full:\n{text}"]
    keep = f"{KEEP} {KEEP_RECORDING}" if "\n## Recording\n" in text else KEEP
    return [keep, f"[{WORKING_RULES}]\n{text}"]


def with_notes(block: str, notes: list[str]) -> str:
    """``block`` with ``notes`` (the skills list, the other agents) as its
    last parts, inside its one wrapper; the notes alone without a block."""
    notes = [n for n in notes if n]
    if not block:
        return "\n\n".join(notes)
    return "\n\n".join([block.removesuffix("\n\n" + FOOTER), *notes, FOOTER])


def start_text(workspace: str, parts: dict, header: str = HEADER) -> str:
    """``parts["recording"]``: the "Recording" section for Orbital's own
    agent; a worker has it in its working rules."""
    out = [f"{header} {ONE_MEMORY}", *working_lead(parts.get("working", ""))]
    if parts.get("recording"):
        out.append(parts["recording"])
    for label, text in parts["rules"].items():
        out.append(f"[{label}]\n{text}")
    if parts["index"]:
        out.append(f"[Index: {topics.shown_path(ProjectPaths(workspace).index)}]\n{HOW}\n"
                   + topics.as_shown("\n".join(parts["index"]), workspace))
    for path, view in parts["old"].items():
        out.append(f"[{path}, being sorted into topics]\n{view}")
    if parts["now"]:
        status = topics.shown_path(ProjectPaths(workspace).project_state)
        out.append(f"[Current status: {status}]\n{parts['now']}")
    return "\n\n".join([*out, FOOTER]) if len(out) > 1 else ""


def _target(line: str) -> str:
    """What an index line is about: its file, else its words."""
    m = re.search(r"→ `([^`]+)`\s*$", line)
    return m.group(1) if m else line


def change_text(before: dict, after: dict) -> str:
    """The rules and index lines that changed, or "". Status is not in it: it
    changes all the time and the agent works from the conversation."""
    out = working_lead(after.get("working", ""), before.get("working", ""))
    old_rules, new_rules = before.get("rules") or {}, after["rules"]
    for label, text in new_rules.items():
        was = old_rules.get(label)
        if was == text:
            continue
        if was and text.startswith(was + "\n"):
            out.append(f"Added to [{label}]:\n{text[len(was):].strip()}")
        else:
            out.append(f"[{label}] now reads, in full:\n{text}"
                       + (f"\n({MOVED_RULES})" if label.startswith(PROJECT_RULES) and was else ""))
    out += [f"[{label}] is empty now; its rules no longer apply."
            + (f" {MOVED_RULES}" if label.startswith(PROJECT_RULES) else "")
            for label in old_rules if label not in new_rules]
    old_lines = list(before.get("index") or [])
    known = set(old_lines)
    fresh = [ln for ln in after["index"] if ln not in known and ln.startswith("- ")
             and ln != "- No topics yet."]
    if fresh:
        out.append("Index lines added or changed:\n" + "\n".join(fresh))
    left = {_target(ln) for ln in after["index"]}
    gone = [_target(ln) for ln in old_lines if ln.startswith("- ") and "→ `" in ln
            and _target(ln) not in left]
    if gone:
        out.append("No longer in the index: " + ", ".join(gone))
    done = [p for p in (before.get("old") or {}) if p not in after["old"]]
    if done:
        out.append("Now sorted into topics, so no longer read: " + ", ".join(done))
    return "\n\n".join([CHANGED_HEADER, *out, FOOTER]) if out else ""


class SentViews:
    """What each worker thread was last sent, on disk so that a restarted
    Orbital sends only what changed: one small file per thread under
    ``<data_dir>/memory_views``. An unreadable one only means it is sent
    whole again."""

    def __init__(self, data_dir: str | None):
        self._dir = os.path.join(data_dir, "memory_views") if data_dir else None
        self._memory: dict[str, dict] = {}

    def _path(self, key: tuple) -> str | None:
        name = hashlib.sha256("\n".join(map(str, key)).encode("utf-8")).hexdigest()[:32]
        return os.path.join(self._dir, name + ".json") if self._dir else None

    def get(self, key: tuple) -> dict | None:
        path = self._path(key)
        if path is None:
            return self._memory.get(repr(key))
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) and isinstance(data.get("parts"), dict) else None
        except (OSError, ValueError):
            return None

    def put(self, key: tuple, parts: dict) -> None:
        data = {"parts": parts}
        path = self._path(key)
        if path is None:
            self._memory[repr(key)] = data
            return
        try:
            os.makedirs(self._dir, exist_ok=True)
            memory_entries._atomic_write(path, json.dumps(data, ensure_ascii=False))
            old = time.time() - KEEP_VIEWS_DAYS * 86400
            with os.scandir(self._dir) as it:
                stale = [e.path for e in it if e.stat().st_mtime < old]
            for p in stale:
                os.remove(p)
        except OSError:
            logger.warning("could not keep what was sent to %s", key, exc_info=True)

    def drop(self, key: tuple) -> None:
        self._memory.pop(repr(key), None)
        path = self._path(key)
        try:
            if path is not None:
                os.remove(path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("could not forget what was sent to %s", key, exc_info=True)


def for_worker(workspace: str, handle: str, sent: dict | None, *, new_thread: bool,
               working: str = "", preferences_path: str = "",
               user_memory_path: str = "") -> tuple[str, dict]:
    """``(text to put before the next message, the parts it leaves the worker
    with)``. ``working`` is its working rules. Everything goes out on a new
    thread, when no record says it was sent, and once to a thread whose
    record holds no working rules: until spec 229 those were in a system
    prompt. Otherwise only what changed, however long the talk has become."""
    parts = {"working": working,
             **collect(workspace, handle, preferences_path=preferences_path,
                       user_memory_path=user_memory_path)}
    known = (sent or {}).get("parts") or {}
    if new_thread:
        return start_text(workspace, parts), parts
    if "index" not in known:       # nothing sent, or before the topics
        return start_text(workspace, parts, MOVED_HEADER), parts
    if working and not known.get("working"):
        return start_text(workspace, parts), parts
    return change_text(known, parts), parts
