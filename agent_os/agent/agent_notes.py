# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Notes other agents keep for a project, put in front of the agents working
in it.

Agents keep notes where no other agent looks (``.workbuddy/memory/``, Claude
Code's folder under ``~/.claude/projects``; ``KNOWN`` lists the places outside
the project's own ``memory/`` folders). An agent is shown each folder of
notes: whose it is, how many files from when to when, what the newest ones
say first, and that it can be searched (:func:`section`). That text has a
hard cap, however many notes there are.

``find``      the notes and the other agents' instruction files. No model.
``section``   the text an agent is shown. A pure function of the files found
              and their lines, so equal inputs give equal bytes.
``offer`` / ``keep_lines``   for ``SHOW_RECORD_LINES`` only: the note's text
              goes into the end-of-turn record and the recording agent writes
              its line (``record_reply``).

The lines are kept in ``<project>/orbital/.agent_notes.json``, a cache the
daemon owns. A missing or broken file reads as empty; an older Orbital never
reads it::

    {"version": 1, "notes": {"<path>": {
        "mtime_ns": 0, "size": 0,      # the note when its line was made
        "line": "what it holds",
        "from": "description" | "excerpt" | "<the agent that wrote it>",
        "asked": {"mtime_ns": 0, "size": 0, "times": 1}}}}  # SHOW_RECORD_LINES

Blocking (file reads): call it off the event loop.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime

from agent_os.agent import memory_entries
from agent_os.agent.project_paths import ProjectPaths
from agent_os.utils.text_io import read_text_lenient

logger = logging.getLogger(__name__)

FILE_NAME = ".agent_notes.json"
MEMORY_DIR = "memory"

#: What an agent is shown of the notes. The switch is ``SHOW``.
#: ``folders``: one entry per folder, with a line from each of its newest
#: notes. No model; a line is the note's own ``description:`` or its first
#: meaningful line.
#: ``excerpts``: the same line for every note, until ``NOTE_LINES_TOKENS``.
#: ``record``: a line for every note, written by the model that writes the
#: end-of-turn record, which is sent the note's text for it.
SHOW_FOLDERS = "folders"
SHOW_EXCERPTS = "excerpts"
SHOW_RECORD_LINES = "record"
SHOW = SHOW_FOLDERS

#: Notes looked at per folder (the newest), and the largest file read.
MAX_NOTES_PER_FOLDER = 100
MAX_NOTE_BYTES = 200_000

#: The longest line shown; an excerpt or a description is cut to it.
LINE_CHARS = 200
#: A line written by an agent is asked for under LINE_CHARS, refused over this.
LINE_REFUSED_OVER = 300
#: An excerpt whose first line is narrower than this takes the next one too
#: (a CJK character counts two).
SHORT_LINE_WIDTH = 40

#: The most the whole section weighs, in tokens, whatever there is to show,
#: and the most one folder's entry takes of it.
SECTION_TOKENS = 800
FOLDER_TOKENS = 300
#: Lines shown under a folder: its newest notes that say something.
FOLDER_LINES = 3
#: The room of the two ways that show a line per note.
NOTE_LINES_TOKENS = 1500

# SHOW_RECORD_LINES: how much note text one record message carries.
NOTES_PER_RECORD = 4
RECORD_NOTE_CHARS = 6_000
RECORD_NOTES_CHARS = 12_000
#: A note nobody gave a usable line for is offered this often, then left
#: alone until it changes.
MAX_ASKS = 2

FOLDERS_HEADING = ("What other agents keep for this project, not loaded here (paths are "
                   "relative to {workspace}):")
FOLDERS_CLOSING = ("Only the newest notes are quoted above; the older ones are in the same "
                   "folder. Before work that may have been done or decided before, search the "
                   "whole folder for a keyword (grep -ri <keyword> <folder>) and read the files "
                   "that match.")
NOTES_HEADING = ("Notes other agents keep for this project (paths are relative to {workspace}). "
                 "Open one when its line matches your task:")

#: Folder name (without its dot) to the agent's name; any other folder keeps
#: its own name.
_AGENT_NAMES = {
    "claude": "Claude Code", "codex": "Codex", "cursor": "Cursor",
    "workbuddy": "WorkBuddy", "codebuddy": "CodeBuddy", "gemini": "Gemini",
    "windsurf": "Windsurf", "opencode": "OpenCode", "copilot": "GitHub Copilot",
    "claude-code": "Claude Code", "copilot-cli": "GitHub Copilot", "pi": "Pi",
    "kimi-code": "Kimi Code", "minimax-code": "MiniMax Code",
}


@dataclass(frozen=True)
class Note:
    path: str            # as shown: workspace-relative, or absolute outside it
    full: str
    owner: str           # the agent's folder name without its dot ("claude")
    mtime_ns: int = 0
    size: int = 0
    fixed: str = ""      # an instruction file's line, the same for everyone
    day: str = ""        # the date in its name, else the day it was changed

    @property
    def agent(self) -> str:
        return _AGENT_NAMES.get(self.owner, self.owner)


@dataclass
class Folder:
    path: str                       # as shown, no trailing slash
    owner: str
    notes: list[Note] = field(default_factory=list)   # newest first
    total: int = 0                  # every note in it, looked at or not
    index: str = ""                 # its own index file, as shown
    first_day: str = ""
    last_day: str = ""

    @property
    def agent(self) -> str:
        """Whose notes; "" for the ``memory/`` at the project's root."""
        return "" if self.path == MEMORY_DIR else _AGENT_NAMES.get(self.owner, self.owner)


@dataclass
class Found:
    instructions: list[Note] = field(default_factory=list)
    folders: list[Folder] = field(default_factory=list)

    @property
    def notes(self) -> list[Note]:
        """Every note, newest first."""
        return _newest(n for f in self.folders for n in f.notes)


def _newest(notes) -> list[Note]:
    """By day, then by the time of the last change, then by path. The day in
    a file's name comes first: a copied or cloned project has new times."""
    return sorted(sorted(notes, key=lambda n: (-n.mtime_ns, n.path)),
                  key=lambda n: n.day, reverse=True)


_NAME_DAY_RE = re.compile(r"(?<!\d)(20\d\d)([-_.]?)(\d\d)\2(\d\d)(?!\d)")


def _day(name: str, mtime: float) -> str:
    m = _NAME_DAY_RE.search(name)
    try:
        return (date(int(m.group(1)), int(m.group(3)), int(m.group(4))) if m
                else date.fromtimestamp(mtime)).isoformat()
    except (ValueError, OverflowError, OSError):
        return ""


# ---------------------------------------------------------------------------
# Finding them
# ---------------------------------------------------------------------------


def _inside(root_real: str, path: str) -> str | None:
    """The real path when it is in the project and not under ``orbital/``."""
    real = os.path.realpath(path)
    if not os.path.normcase(real).startswith(
            os.path.normcase(root_real.rstrip(os.sep) + os.sep)):
        return None
    first = os.path.relpath(real, root_real).split(os.sep)[0]
    return None if first.casefold() == "orbital" else real


def _folder(full: str, shown: str, owner: str, *, keep=None) -> Folder | None:
    """The notes directly in ``full``. ``keep(path)`` refuses one."""
    folder = Folder(shown, owner)
    ending, index = layout(owner)
    try:
        entries = [e for e in os.scandir(full) if e.name.lower().endswith(ending)]
    except OSError:
        return None
    for e in entries:
        try:
            if not e.is_file() or (keep is not None and not keep(e.path)):
                continue
            if e.name == index:
                folder.index = f"{shown}/{e.name}"
                continue
            st = e.stat()
        except OSError:
            continue
        if not st.st_size:
            continue
        folder.total += 1
        if day := _day(e.name, st.st_mtime):
            folder.first_day = min(folder.first_day or day, day)
            folder.last_day = max(folder.last_day, day)
        if st.st_size <= MAX_NOTE_BYTES:
            folder.notes.append(Note(f"{shown}/{e.name}", e.path, owner,
                                     st.st_mtime_ns, st.st_size, day=day))
    folder.notes = _newest(folder.notes)[:MAX_NOTES_PER_FOLDER]
    return folder if folder.total else None


def _instructions(workspace: str, root_real: str) -> list[Note]:
    from agent_os.daemon_v2.agent_md_seeder import is_seeded_agent_md
    out = []
    for name, owner, line in (
            ("CLAUDE.md", "claude", "Claude Code's own instructions for this project"),
            ("AGENTS.md", "codex", "the project's instructions for agents; Codex and others load it"),
            (".cursor/rules", "cursor", "Cursor's own rules for this project")):
        full = os.path.join(workspace, *name.split("/"))
        if (os.path.exists(full) if owner == "cursor" else os.path.isfile(full)) \
                and _inside(root_real, full) \
                and not (name == "AGENTS.md" and is_seeded_agent_md(full)):
            out.append(Note(name, full, owner, fixed=line))
    return out


def claude_folders(workspace: str) -> list[str]:
    """Claude Code's memory folders for this project: those its sessions name,
    and the one with the project's name, whose sessions may be gone or began
    in a folder of the project. The name is not exact (``a/b`` and ``a-b``
    share one), so not when a session there names another such folder."""
    from agent_os.agent.transports.sdk_transport import SDKTransport
    from agent_os.onboarding import import_scanner
    from agent_os.onboarding.history_paths import claude_dir, history_home
    from agent_os.onboarding.workspace_pointers import claude_memory_dirs
    out = list(claude_memory_dirs(workspace))
    slug = SDKTransport.claude_project_slug
    home = os.path.join(claude_dir(history_home()), "projects", slug(workspace))
    full = os.path.join(home, MEMORY_DIR)
    try:
        if full in out or not any(e.is_file() and e.name.lower().endswith(".md") for e in os.scandir(full)):
            return out
    except OSError:
        return out
    ran = [cwd for p in import_scanner._jsonl_files(home) if (cwd := import_scanner._claude_session_cwd(p))]
    if not any(slug(cwd) == slug(workspace) and import_scanner.path_key(cwd) != import_scanner.path_key(workspace)
               for cwd in ran):
        out.append(full)
    return out


def _md_files(folder: str) -> list[str]:
    try:
        return sorted(e.path for e in os.scandir(folder) if e.is_file() and e.name.lower().endswith(".md"))
    except OSError:
        return []


def _claude_files(workspace: str) -> list[str]:
    return [path for folder in claude_folders(workspace) for path in _md_files(folder)]


def _codex_header(path: str) -> dict[str, str]:
    """The ``key: value`` lines Codex's own code puts on top of a summary, up
    to the first empty line. What follows is text a model wrote."""
    out: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    break
                key, _colon, value = line.partition(":")
                out.setdefault(key.strip(), value.strip())
    except OSError:
        return {}
    return out


def _codex_files(workspace: str) -> list[str]:
    """Codex's summaries of the chats in this project's folder. It keeps those
    of all projects together, and one chat can be in both of its stores: the
    newer summary counts."""
    from agent_os.onboarding.history_paths import codex_dir
    from agent_os.onboarding.import_scanner import path_key
    newest: dict[str, tuple[float, str, str]] = {}
    for store in ("memories", "memories_v2"):
        for path in _md_files(os.path.join(codex_dir(), store, "rollout_summaries")):
            head = _codex_header(path)
            thread, cwd = head.get("thread_id"), head.get("cwd", "")
            try:
                updated = datetime.fromisoformat(head.get("updated_at", "")).timestamp()
            except (ValueError, OverflowError, OSError):
                continue
            if thread and os.path.isabs(cwd) and (thread not in newest or updated > newest[thread][0]):
                newest[thread] = (updated, cwd, path)
    here = path_key(workspace)
    return [path for _updated, cwd, path in newest.values() if path_key(cwd) == here]


@dataclass(frozen=True)
class Known:
    """Where one agent keeps its memory, in plain files Orbital can find by
    path. What an agent remembers about all projects is never read."""
    owner: str
    files: Callable[[str], list[str]]   # workspace -> its notes on that project
    ending: str = ".md"
    index: str = ""                     # the agent's own index file
    #: The folder holds other projects' notes too. It is read for the merge
    #: card and the merge only (``topic_import``), never by ``find``, so no
    #: agent is shown it and no message opens it.
    shared: bool = False


#: An agent gets a row, and is named to users, only together with a fixture
#: made from real files of it.
KNOWN = (Known("claude", _claude_files, index="MEMORY.md"),)

#: Not in ``KNOWN`` yet: no real summary has confirmed this layout, which is
#: from Codex's docs and source.
CODEX = Known("codex", _codex_files, shared=True)


def layout(owner: str) -> tuple[str, str]:
    """The ending of ``owner``'s notes, and the name of its index file or ""."""
    return next(((k.ending, k.index) for k in KNOWN if k.owner == owner), (".md", ""))


def folders_of(known: Known, workspace: str) -> list[str]:
    return list(dict.fromkeys(os.path.dirname(path) for path in known.files(workspace)))


def find(workspace: str) -> Found:
    """The notes of a project: ``memory/*.md`` at its root or directly in one
    of its root dot-folders, the folders agents keep for it elsewhere
    (``KNOWN``, without the shared ones), and other agents' instruction files
    at the root. Nothing under ``orbital/``, nothing a link takes out of the
    project. Reads names and sizes only."""
    found = Found()
    if not workspace or not os.path.isdir(workspace):
        return found
    root_real = os.path.realpath(workspace)
    try:
        dots = sorted(e.name for e in os.scandir(workspace) if e.name.startswith("."))
    except OSError:
        dots = []
    seen: set[str] = set()
    for parent in ("", *dots):
        full = os.path.join(workspace, parent, MEMORY_DIR)
        real = _inside(root_real, full) if os.path.isdir(full) else None
        if real is None or real in seen:
            continue
        seen.add(real)
        shown = f"{parent}/{MEMORY_DIR}" if parent else MEMORY_DIR
        folder = _folder(full, shown, parent[1:] if parent else MEMORY_DIR,
                         keep=lambda p: _inside(root_real, p) is not None)
        if folder is not None:
            found.folders.append(folder)
    for known in KNOWN:
        if known.shared:
            continue
        try:
            for full in folders_of(known, workspace):
                if os.path.realpath(full) in seen:
                    continue
                folder = _folder(full, full.replace("\\", "/").rstrip("/"), known.owner)
                if folder is not None:
                    found.folders.append(folder)
        except Exception:  # noqa: BLE001 — the other notes still count
            logger.warning("agent notes: the folder of %s not read for %s", known.owner, workspace,
                           exc_info=True)
    found.instructions = _instructions(workspace, root_real)
    return found


# ---------------------------------------------------------------------------
# A line without a model
# ---------------------------------------------------------------------------

_LIST_MARK_RE = re.compile(r"^(?:>\s*)*(?:(?:[-*+]|\d+[.)])\s+)?(?:\[[ xX]\]\s+)?")
_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_DATE_WORD_RE = re.compile(
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
    r"|(?:mon|tue(?:s)?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?"
    r"|st|nd|rd|th|am|pm|[tz])(?![a-z])"
    r"|(?:周|星期|礼拜)[一二三四五六日天]|[年月日号時时分秒]|上午|下午", re.I)


def _says_something(text: str) -> bool:
    """More than a date, a time, or punctuation."""
    return any(ch.isalpha() for ch in _DATE_WORD_RE.sub("", text))


def _width(text: str) -> int:
    return sum(1 if ch.isascii() else 2 for ch in text)


def clip(text: str, limit: int = LINE_CHARS) -> str:
    """``text`` on one line, cut at a word (or CJK character) to ``limit``."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit - 1]
    if text[limit - 1].isascii() and not text[limit - 1].isspace() and cut[-1:].isascii():
        space = cut.rfind(" ")
        if space >= limit // 2:
            cut = cut[:space]
    return cut.rstrip(" ,;:，；：、") + "…"


def excerpt(text: str, name: str = "") -> str:
    """What a note says first, as one line: its first line that is more than
    a date or the file's own name, with the next one when that is very short.
    "" when it has none."""
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[0].strip() == "---":           # frontmatter
        end = next((i for i, ln in enumerate(lines[1:], 1) if ln.strip() == "---"), None)
        lines = lines[end + 1:] if end is not None else lines[1:]
    own = re.sub(r"[\W_]+", "", os.path.splitext(name)[0]).casefold()
    out = ""
    for line in re.sub(r"<!--.*?(?:-->|\Z)", "", "\n".join(lines), flags=re.S).split("\n"):
        line = line.strip()
        if line.startswith(("```", "~~~")):
            continue
        heading = re.match(r"#{1,6}\s+(.*?)\s*#*$", line)
        plain = heading.group(1) if heading else _LIST_MARK_RE.sub("", line, count=1)
        plain = _LINK_RE.sub(r"\1", plain).replace("**", "").replace("`", "")
        plain = " ".join(plain.split())
        if not _says_something(plain) or (
                own and re.sub(r"[\W_]+", "", plain).casefold() == own):
            continue
        if out:
            return clip(out + plain)
        if _width(plain) >= SHORT_LINE_WIDTH:
            return clip(plain)
        out = plain.rstrip(":：") + (": " if heading or plain[-1] in ":：" else "; ")
    return clip(out.rstrip("; :"))


def _description(full: str) -> str:
    from agent_os.onboarding.sources.claude_code import _frontmatter, _one_line
    return clip(_one_line(_frontmatter(full).get("description")) or "")


# ---------------------------------------------------------------------------
# The kept lines
# ---------------------------------------------------------------------------

_lock = threading.Lock()


def _state_path(workspace: str) -> str:
    return os.path.join(ProjectPaths(workspace).orbital_dir, FILE_NAME)


def load(workspace: str) -> dict[str, dict]:
    """The kept entries by note path; empty when there is no usable file."""
    try:
        with open(_state_path(workspace), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    notes = data.get("notes") if isinstance(data, dict) else None
    if not isinstance(notes, dict):
        return {}
    return {k: v for k, v in notes.items() if isinstance(v, dict)}


def _save(workspace: str, entries: dict[str, dict]) -> None:
    path = _state_path(workspace)
    if not os.path.isdir(os.path.dirname(path)):
        return                      # nothing appears in a project not in use
    try:
        memory_entries._atomic_write(path, json.dumps(
            {"version": 1, "notes": entries}, ensure_ascii=False, indent=1, sort_keys=True))
    except OSError:
        logger.warning("agent notes: cannot write %s", path, exc_info=True)


def _same(note: Note, kept) -> bool:
    return (isinstance(kept, dict) and kept.get("mtime_ns") == note.mtime_ns
            and kept.get("size") == note.size)


def _line(entry: dict | None) -> str:
    line = (entry or {}).get("line")
    return clip(line, LINE_REFUSED_OVER) if isinstance(line, str) else ""


def refresh(workspace: str, found: Found, show: str | None = None) -> dict[str, dict]:
    """The entries with every line that needs no model brought up to date (a
    note is read only when it changed), and those of deleted notes gone.
    ``SHOW_FOLDERS`` reads each folder's newest notes only."""
    show = show or SHOW
    with _lock:
        entries = load(workspace)
        before = json.dumps(entries, sort_keys=True)
        for path in list(entries):
            if not os.path.isfile(os.path.join(workspace, path)):
                del entries[path]
        for folder in found.folders:
            have = 0
            for i, note in enumerate(folder.notes):
                if show == SHOW_FOLDERS and (have >= FOLDER_LINES or i >= 3 * FOLDER_LINES):
                    break
                entry = entries.get(note.path)
                if _same(note, entry) and _line(entry):
                    have += 1
                    continue
                line, source = _description(note.full), "description"
                if not line and show != SHOW_RECORD_LINES:
                    text = read_text_lenient(note.full)
                    line, source = excerpt(text or "", os.path.basename(note.full)), "excerpt"
                if line:
                    have += 1
                    entries[note.path] = {"mtime_ns": note.mtime_ns, "size": note.size,
                                          "line": line, "from": source}
                elif show != SHOW_RECORD_LINES:
                    entries.pop(note.path, None)
                # Else the old line stands until the record writes the next.
        if json.dumps(entries, sort_keys=True) != before:
            _save(workspace, entries)
        return entries


# ---------------------------------------------------------------------------
# What an agent is shown
# ---------------------------------------------------------------------------


def _is_own(owner: str, receiver: str) -> bool:
    """``claude`` is ``claude-code``'s own folder, ``codex`` is ``codex``'s."""
    base = receiver.split(":", 1)[0]
    return bool(base) and (base == owner or base.startswith(owner + "-"))


def _tokens(lines: list[str]) -> float:
    return memory_entries.est_tokens("\n".join(lines) + "\n")


def _clip_tokens(text: str, tokens: float) -> str:
    """``text`` cut to ``tokens`` (``est_tokens``: four ASCII characters or
    one other character a token)."""
    used = 0.0
    for i, ch in enumerate(text):
        used += 0.25 if ch.isascii() else 1
        if used > tokens:
            return clip(text, max(i, 2))
    return text


def _folder_entry(folder: Folder, entries: dict[str, dict]) -> list[str]:
    """One folder: whose notes, how many, from when to when; what its newest
    notes say; its own index. At most ``FOLDER_TOKENS``."""
    whose = f"{folder.agent}'s notes" if folder.agent else "notes"
    days = "–".join(dict.fromkeys(d for d in (folder.first_day, folder.last_day) if d))
    head = f"{folder.path}/ — {whose}, {folder.total} file{'s'[:folder.total != 1]}"
    out = [head + (f", {days}" if days else "")]
    tail = [f"  index: {folder.index}"] if folder.index else []
    lines = [line for n in folder.notes[:3 * FOLDER_LINES]
             if (line := _line(entries.get(n.path)))][:FOLDER_LINES]
    # An equal share each, so three long ones never crowd one out.
    share = (FOLDER_TOKENS - _tokens(out + tail)) / FOLDER_LINES - 2
    if share >= 10:
        out += [f"  - {_clip_tokens(line, share)}" for line in lines]
    return out + tail


def _render_folders(workspace: str, instructions: list[Note], folders: list[Folder],
                    entries: dict[str, dict]) -> str:
    lines = [FOLDERS_HEADING.format(workspace=workspace)]
    lines += [f"{n.path} — {n.fixed}" for n in instructions]
    closing = [FOLDERS_CLOSING] if folders else []

    def count(rest: list[Folder]) -> list[str]:
        if not rest:
            return []
        return [f"{len(rest)} more folder{'s'[:len(rest) != 1]} of notes "
                f"({sum(f.total for f in rest)} files): {MEMORY_DIR}/ in the project's "
                "dot-folders"]
    folders = sorted(sorted(folders, key=lambda f: f.path),
                     key=lambda f: f.last_day, reverse=True)
    for i, folder in enumerate(folders):
        entry = _folder_entry(folder, entries)
        if _tokens(lines + entry + count(folders[i + 1:]) + closing) > SECTION_TOKENS:
            lines += count(folders[i:])
            break
        lines += entry
    lines += closing
    # Only a project path of extraordinary length gets here.
    return "\n".join(lines) if _tokens(lines) <= SECTION_TOKENS else ""


def _render_notes(workspace: str, instructions: list[Note], folders: list[Folder],
                  entries: dict[str, dict]) -> str:
    """A line per note, newest first; what has no line, or no room, is only
    counted."""
    rows = [(n.path, f"{n.path} — {n.fixed}") for n in instructions]
    rows += [(n.path, f"{n.path} — {line}")
             for n in _newest(n for f in folders for n in f.notes)
             if (line := _line(entries.get(n.path)))]
    lines = [NOTES_HEADING.format(workspace=workspace)]
    used = _tokens(lines)
    shown = set()
    for path, row in rows:
        used += _tokens([row])
        if used > NOTE_LINES_TOKENS:
            break
        lines.append(row)
        shown.add(path)
    more = []
    for f in folders:
        left = f.total - sum(n.path in shown for n in f.notes)
        if left:
            more.append(f"{left} more in {f.path}/" + (f" (index: {f.index})" if f.index else ""))
    if more:
        lines.append("; ".join(more))
    return "\n".join(lines)


def render(workspace: str, found: Found, entries: dict[str, dict], receiver: str = "",
           show: str | None = None) -> str:
    """The section for ``receiver`` (an agent's handle; "" is Orbital's own
    agent), or "" when no other agent keeps anything."""
    folders = [f for f in found.folders if not _is_own(f.owner, receiver)]
    instructions = [n for n in found.instructions if not _is_own(n.owner, receiver)]
    if not folders and not instructions:
        return ""
    draw = _render_folders if (show or SHOW) == SHOW_FOLDERS else _render_notes
    return draw(workspace, instructions, folders, entries)


def section(workspace: str, receiver: str = "", show: str | None = None) -> str:
    """:func:`render` from the disk. Never raises: "" on any trouble."""
    try:
        found = find(workspace)
        if not found.instructions and not found.folders:
            return ""
        return render(workspace, found, refresh(workspace, found, show), receiver, show)
    except Exception:  # noqa: BLE001 — a message goes out without the notes
        logger.warning("agent notes: no section for %s", workspace, exc_info=True)
        return ""


# ---------------------------------------------------------------------------
# A line from the end-of-turn record (SHOW_RECORD_LINES)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Offer:
    note: Note
    text: str


def _head(text: str, limit: int) -> str:
    text = text.replace("\x00", "").strip()
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    return text[:cut if cut > 0 else limit].rstrip() + "\n(cut here)"


def offer(workspace: str) -> list[Offer]:
    """The notes the next record asks a line for, with their text. Always
    empty unless ``SHOW`` is ``SHOW_RECORD_LINES``. Never raises."""
    if SHOW != SHOW_RECORD_LINES:
        return []
    out: list[Offer] = []
    try:
        found = find(workspace)
        entries = refresh(workspace, found)
        room = RECORD_NOTES_CHARS
        for note in found.notes:
            if len(out) >= NOTES_PER_RECORD:
                break
            entry = entries.get(note.path) or {}
            asked = entry.get("asked")
            if _same(note, entry) and _line(entry) and entry.get("from") != "excerpt":
                continue
            if _same(note, asked) and asked.get("times", 0) >= MAX_ASKS:
                continue
            text = _head(read_text_lenient(note.full) or "", RECORD_NOTE_CHARS)
            if not text:
                continue
            if len(text) > room:
                break
            room -= len(text)
            out.append(Offer(note, text))
    except Exception:  # noqa: BLE001 — a record goes out without the notes
        logger.warning("agent notes: none offered for %s", workspace, exc_info=True)
    return out


def keep_lines(workspace: str, offered: list[Offer], lines: dict[str, str], agent: str) -> None:
    """Keep the lines ``agent`` wrote for the offered notes, as of the text it
    was shown (a note changed since is offered again). One without a line
    counts as asked. Never raises."""
    try:
        with _lock:
            entries = load(workspace)
            for o in offered:
                stamp = {"mtime_ns": o.note.mtime_ns, "size": o.note.size}
                entry = entries.get(o.note.path) or {}
                if line := lines.get(o.note.path):
                    entries[o.note.path] = {**stamp, "line": line, "from": agent}
                    continue
                asked = entry.get("asked")
                times = asked.get("times", 0) if _same(o.note, asked) else 0
                entries[o.note.path] = {**entry, "asked": {**stamp, "times": times + 1}}
            _save(workspace, entries)
    except Exception:  # noqa: BLE001 — the record itself is not affected
        logger.warning("agent notes: lines not kept for %s", workspace, exc_info=True)
