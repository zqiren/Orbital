# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Topics: the project's lasting notes, one folder per topic, one file per note.

Files, all under ``orbital/`` of the project:

- ``topics/<topic>/_topic.md``  the topic's header: ``format``, ``title``,
                                ``when`` (the moment to look there), and
                                ``list-<part>`` for each part of its list.
- ``topics/<topic>/<note>.md``  one note.
- ``topics/<topic>/_list.md``   one line per note, built by Orbital. What an
                                agent opens first.
- ``topics/<topic>/_list-<part>.md``  the lines of one part. A topic whose list
                                is full divides the list, not the folder: a
                                note names its part in its label ``part`` and
                                stays where it is.
- ``topics/_all.md``            every topic's line, only while the index cannot
                                hold them all.
- ``topics/_tray.md``           notes not sorted into a topic yet, in one file.
- ``topics/history/<topic>.md`` notes of that topic that were replaced.
- ``INDEX.md``                  key files first, then one line per topic, which
                                Orbital builds between two markers.
- ``.topics.json``              Orbital's own bookkeeping. Losing it loses no
                                note.

A note is the entry every memory file already uses: a ``- `` bullet, one
hidden ``<!--mem …-->`` line under it, optional indented detail. The hidden
line gains labels (``LABELS`` below). Labels this version does not know are
kept byte for byte, because the hidden line is edited in place.

A note file Orbital writes is named after the note's id. One an agent or a
person wrote keeps its name and gets the id inside. If it holds two bullets it
is two notes in one file: each has its own id and its own line in the list,
and one can leave without the other. Nothing splits the file.

The files belong to the user as much as to Orbital, so a write changes only
the lines it is about; the lists (``is_built``) alone are Orbital's and are
built from scratch. A topic with a higher ``format`` number, or a file that is not valid
UTF-8, is shown and indexed but never rewritten.

Every write here compares the file with what was read just before replacing
it (``_replace``), because agents and people write these files without any
lock. A file keeps the line endings and the byte order mark it has; a new one
gets LF on every system, so a project synced between computers stays the same.
Moves write the destination first and the source second: a stop in between
leaves a duplicate, which ``reconcile`` removes by id.

What Orbital remembers of all notes between two uses is one table per project
in memory (``Table``): which topic and file holds an id, a hash of the note's
words, its first line. It is built from the files at the first use after a
start. A write passes the names of the topics it changed to ``refresh``;
writes by others are found by the change times and sizes of the files
(``Table.changed``). The table says where to look: no note is written from it,
and none is taken away without reading the file that holds the other copy.
"""

from __future__ import annotations

import bisect
import codecs
import contextlib
import hashlib
import itertools
import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace

from agent_os.agent import memory_entries, state_blocks, user_flags

logger = logging.getLogger(__name__)

# The one switch. While it is False no project is changed to topics and
# every reader and writer behaves as before.
ENABLED = True

FORMAT = 2
TRAY = "_tray"
STATE_FILENAME = ".topics.json"

LABELS = (
    "kind",         # lesson | decision | fact | file | rule (the user's own words)
    "by",           # the agent that wrote it
    "source",       # where an imported note came from
    "before",       # the action this note warns about; it leads its list
    "also",         # another topic it belongs to as well (comma separated)
    "replaces",     # id(s) of the note(s) it replaced
    "replaced_by",  # on a note in history: the id that replaced it
    "disagrees",    # id(s) of notes that say something else
    "unconfirmed",  # an agent inferred it, the user did not say it
    "section",      # the heading it stood under in the old file
    "split_from",   # the id of the old note it was cut out of
    "part",         # the part of its topic's list it stands in
)
KINDS = ("lesson", "decision", "fact", "file", "rule")

TOPICS_OPEN = "<!--topics:start (built by Orbital from the topic files)-->"
TOPICS_CLOSE = "<!--topics:end-->"
TOPICS_HEADING = "## Topics: open the list before you start"
TRAY_HEADING = "### Not sorted yet: details in `orbital/topics/_tray.md`"
HISTORY_LINE = "- Replaced notes that no topic links to; only for searching →"

_OPEN_RE = re.compile(r"^\s*<!--\s*topics:start\b")
MORE_TOPICS = "Look here when no line above fits →"
#: The topic lines of the index hold at most this much, as an agent sees them.
INDEX_LINES = 80
INDEX_TOKENS = 3000
#: The first list of a topic: over it the topic's own notes are divided over
#: parts, and the notes of other topics that name it get only what is left.
LIST_TOKENS = 4000              # about 80 notes

_CLOSE_RE = re.compile(r"^\s*<!--\s*topics:end\b")
# Also in the words of an earlier build ("the file", "no topic page").
_FIXED_LINE_RE = re.compile(r"^(?:\s*## Topics: open the (?:file|list) before you start\s*$"
                            r"|- Replaced notes that no topic (?:page )?links to; only for searching →"
                            r"|- \d+ more topics?\. Look here when no line above fits →)")
_TOPIC_LINE_RE = re.compile(r"→ `orbital/topics/(?P<name>[^`/]+)/_list\.md`\s*$")
_ORBITAL_PATH_RE = re.compile(r"(?<![\w/\\.\-])orbital/")
_HEADER_KEY_RE = re.compile(r"^(?P<key>[A-Za-z_][\w-]*):[ \t]*(?P<value>.*)$")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)),
                     *(f"lpt{i}" for i in range(10))}
_RESERVED = {*_WINDOWS_RESERVED, "history", "tray"}
_TRAY_HEADLINE_TOKENS = 34
LABEL_MAX_CHARS = 160
LIST_LINE_CHARS = 170


class Changed(RuntimeError):
    """The file on disk is not the one that was read."""


class ReadOnly(RuntimeError):
    """The file may not be rewritten by this version."""


# --- paths and locks -------------------------------------------------------

_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


def lock(workspace: str) -> threading.RLock:
    """Held for the short, file-only part of every change. Callers that also
    talk to an agent or a model hold ``memory_editor.record_lock`` instead and
    take this one inside."""
    key = os.path.realpath(workspace)
    with _locks_guard:
        return _locks.setdefault(key, threading.RLock())


def orbital_dir(workspace: str) -> str:
    return os.path.join(workspace, "orbital")


def topics_dir(workspace: str) -> str:
    return os.path.join(workspace, "orbital", "topics")


def topic_dir(workspace: str, name: str) -> str:
    return os.path.join(topics_dir(workspace), name)


def page_path(workspace: str, name: str) -> str:
    """The file to open first: a topic's list, or the tray."""
    return os.path.join(topics_dir(workspace), f"{TRAY}.md") if name == TRAY else \
        os.path.join(topic_dir(workspace, name), "_list.md")


def history_path(workspace: str, name: str) -> str:
    return os.path.join(topics_dir(workspace), "history", f"{name}.md")


def index_path(workspace: str) -> str:
    return os.path.join(orbital_dir(workspace), "INDEX.md")


def rel_page(name: str) -> str:
    """``page_path`` as the index shows it; ``history/<topic>`` is a file too."""
    return f"orbital/topics/{name}.md" if name == TRAY or "/" in name else f"orbital/topics/{name}/_list.md"


def shown_path(path: str) -> str:
    """``path`` as agents are shown it: with ``/`` throughout. On Windows that
    opens in every tool and shell agents use there, Git Bash included, which
    takes a ``\\`` for an escape. Elsewhere a ``\\`` is part of a name and stays."""
    return path.replace(os.sep, "/")


def absolute(text: str, workspace: str) -> str:
    """``orbital/…`` in ``text`` as a full path: a session that works in a git
    worktree has no ``orbital/`` folder of its own. A full path of the project
    stays, also when a folder in it is called ``my orbital``."""
    root = shown_path(orbital_dir(workspace))
    full = re.escape(shown_path(workspace).rstrip("/") + "/")
    return re.sub(f"({full})|{_ORBITAL_PATH_RE.pattern}", lambda m: m.group(1) or root + "/", text)


def as_shown(text: str, workspace: str) -> str:
    """Index lines as an agent is sent them: the heading says once, in full,
    where the topics are, and a topic's line only names its folder."""
    root = shown_path(topics_dir(workspace))
    text = re.sub(rf"→ `{re.escape(root)}/([^`/\n]+)/_list\.md`[ \t]*$", r"→ `\1`", absolute(text, workspace), flags=re.M)
    return text.replace(TOPICS_HEADING, f"## Topics: before you start, open `{root}/<name>/_list.md` for the line that matches")


def is_built(name: str) -> bool:
    """Is a file of this name in ``topics/`` or a topic's folder one that
    Orbital builds from the notes? Nothing in it is a note."""
    name = name.lower()
    return name in ("_list.md", "_all.md") or name.startswith("_list-") and name.endswith(".md")


def all_path(workspace: str) -> str:
    return os.path.join(topics_dir(workspace), "_all.md")


def page_name_for_path(resolved_path: str, workspace: str) -> str | None:
    """``_tray`` for the tray, ``<topic>/<file>`` for any ``.md`` file of a
    topic folder (``_topic`` and ``_list`` included), None for everything else."""
    try:
        rel = os.path.relpath(os.path.realpath(resolved_path), os.path.realpath(topics_dir(workspace)))
    except (OSError, ValueError):              # ValueError: another drive
        return None
    parts = rel.split(os.sep)
    if rel == f"{TRAY}.md":
        return TRAY
    if len(parts) != 2 or not _is_topic_name(parts[0]) or not parts[1].endswith(".md"):
        return None
    return f"{parts[0]}/{parts[1][:-3]}"


def _is_topic_name(name: str) -> bool:
    return name[:1] not in ("_", ".") and name.lower() != "history"


def valid_name(name: str) -> bool:
    return bool(_NAME_RE.match(name)) and name not in _RESERVED


def new_topic_name(wanted: str, title: str, taken) -> str:
    """A fixed file name in plain letters, unique among ``taken``."""
    base = re.sub(r"[^a-z0-9]+", "-", (wanted or "").lower()).strip("-")[:36].strip("-")
    if not base or base in _RESERVED:
        ascii_title = re.sub(r"[^a-z0-9]+", "-", (title or "").lower()).strip("-")[:36].strip("-")
        only_ascii = all(ord(c) < 128 for c in title or "")
        base = ascii_title if ascii_title and only_ascii and ascii_title not in _RESERVED \
            else "topic-" + hashlib.sha1((title or wanted or "").encode("utf-8")).hexdigest()[:6]
    taken = {t.lower() for t in taken}
    name, n = base, 2
    while name in taken:
        name, n = f"{base}-{n}", n + 1
    return name


# --- the hidden line -------------------------------------------------------

def clean_label(value: str, limit: int = LABEL_MAX_CHARS) -> str:
    """One line that cannot close or break the hidden comment."""
    out = " ".join(str(value or "").replace("-->", "→").replace("<!--", "").split())
    return out if len(out) <= limit else out[: limit - 1].rstrip() + "…"


def _label_text(key: str, value: str) -> str:
    if value == "" or re.search(r'[\s"]', value) or "--" in value:
        value = user_flags._quote(value)
    return f"{key}:{value}"


def set_labels(lines: list[str], labels: dict[str, str | None]) -> list[str]:
    """``lines`` (one note) with ``labels`` set in its hidden line, everything
    else in that line left as it is. ``None`` removes a label."""
    text = "\n".join(lines)
    m = state_blocks._COMMENT_RE.search(text)
    if m is None:
        body = " ".join(_label_text(k, v) for k, v in labels.items() if v is not None)
        return [lines[0], f"{state_blocks.COMMENT_INDENT}<!--mem {body}-->", *lines[1:]]
    body = m.group("body")
    for key, value in labels.items():
        spot = next((a for a in user_flags._ATTR_RE.finditer(body) if a.group("key") == key), None)
        if value is None:
            if spot:
                body = body[:spot.start()].rstrip() + body[spot.end():]
        elif spot:
            body = body[:spot.start()] + _label_text(key, value) + body[spot.end():]
        else:
            body = body.rstrip() + " " + _label_text(key, value)
    out = text[:m.start("body")] + body + text[m.end("body"):]
    return out.split("\n")


def words(block_or_lines) -> str:
    """The note's words: no hidden line, list marker or layout. Two notes with
    the same words are the same note."""
    lines = block_or_lines.lines if isinstance(block_or_lines, state_blocks.Block) else block_or_lines
    text = state_blocks._COMMENT_RE.sub("", "\n".join(lines))
    m = state_blocks._BULLET_START_RE.match(text.split("\n", 1)[0])
    if m:
        text = text[len(m.group("prefix")):]
    return " ".join(text.split())


def split_ids(value: str | None) -> list[str]:
    return [x for x in re.split(r"[,\s]+", value or "") if x]


def make_note(text: str, detail: list[str] = (), **labels: str) -> list[str]:
    """Lines of a new note. Detail that would read as a heading or a second
    note is indented far enough to stay part of this one."""
    body = [ln.rstrip() for ln in detail if ln.strip()]
    body = [state_blocks._COMMENT_RE.sub("", ln).replace("<!--", "<!- -") for ln in body]
    body = [ln for ln in body if ln.strip()]
    out = ["- " + " ".join(text.replace("<!--", "<!- -").split())]
    pairs = " ".join(_label_text(k, clean_label(v) if k not in ("id",) else v)
                     for k, v in labels.items() if v)
    if pairs:
        out.append(f"{state_blocks.COMMENT_INDENT}<!--mem {pairs}-->")
    pad = "    " if any(state_blocks._HEADING_RE.match("  " + ln) for ln in body) else "  "
    out.extend(pad + ln for ln in body)
    return out


# --- pages -----------------------------------------------------------------

@dataclass
class Page:
    """One file of notes (the tray, a history file, a note file), or a topic
    with everything in its folder. Of a topic, ``path``, ``raw``, ``head``,
    ``fields`` and ``body`` are those of ``_topic.md``; ``lines`` and ``notes``
    are those of its note files (``files``), notes in the order of the list."""
    name: str
    path: str
    raw: bytes | None              # None: the file could not be read at all
    head: list[str]                # header lines as found, fences included
    fields: dict[str, str]
    body: str                      # everything after the header
    writable: bool
    lines: list[str] = field(default_factory=list)
    notes: list[state_blocks.Block] = field(default_factory=list)
    files: list[Page] | None = None                    # None: this is one file

    @property
    def readable(self) -> bool:
        return self.raw is not None

    @property
    def exists(self) -> bool:
        return bool(self.raw or self.files)

    @property
    def parts(self) -> list[Page]:
        """The files the notes stand in."""
        return [self] if self.files is None else self.files

    def file_of(self, b: state_blocks.Block) -> Page:
        """The file that holds ``b``, one of ``notes``."""
        return self.files_of([b])[0]

    def files_of(self, notes: list[state_blocks.Block]) -> list[Page]:
        ends = list(itertools.accumulate(len(f.lines) for f in self.parts))
        return [self.parts[bisect.bisect_right(ends, b.start)] for b in notes]

    @property
    def title(self) -> str:
        if self.fields.get("title"):
            return self.fields["title"]
        for ln in self.lines:
            if state_blocks.heading_level(ln):
                return state_blocks.heading_text(ln)
        return self.name.replace("-", " ")

    @property
    def when(self) -> str:
        return self.fields.get("when") or self.title

    @property
    def text(self) -> str:
        return "\n".join([*self.head, self.body]) if self.head else self.body

    @property
    def tokens(self) -> float:
        return memory_entries.est_tokens("\n".join(self.lines))


def _header(text: str) -> tuple[list[str], dict[str, str], str]:
    """``(header lines, its fields, body)``. A header someone broke (no
    closing line) ends at the first line that is not ``key: value``."""
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return [], {}, text
    fields: dict[str, str] = {}
    for i, ln in enumerate(lines[1:], 1):
        if ln.strip() == "---":
            return lines[:i + 1], fields, "\n".join(lines[i + 1:])
        m = _HEADER_KEY_RE.match(ln)
        if m:
            fields[m.group("key")] = m.group("value").strip()
        elif ln.strip() and not ln[:1].isspace() and not ln.startswith("#"):
            break
    else:
        i = len(lines)
    if not fields:
        return [], {}, text            # a ruled line, not a header
    last = max(k for k in range(1, i) if _HEADER_KEY_RE.match(lines[k]))
    return [*lines[:last + 1], "---"], fields, "\n".join(lines[last + 1:])


_FENCE_RE = re.compile(r"^(?P<pad>\s*)(?:(?:[-*+]|\d+[.)])\s+)*(?P<mark>`{3,}|~{3,})(?P<info>.*)$")


def starts_note(line: str) -> bool:
    return state_blocks.is_bullet_line(line) or bool(re.match(r"^[*+]\s", line))


def code_spans(lines: list[str]) -> list[tuple[int, int]]:
    """``(first line, last line)`` of every code block between ``` or ~~~
    marks. An indented one belongs to the note above it and ends at the
    latest where that note does. A mark nobody closed must not take the notes
    after it along: one at the margin holds the lines right under it, an
    indented one nothing."""
    marks = {i: m for i, ln in enumerate(lines) if (m := _FENCE_RE.match(ln))
             and not (m.group("mark")[0] == "`" and "`" in m.group("info"))}

    def closes(j: int, m) -> bool:
        k = marks.get(j)
        return bool(k and not k.group("info").strip() and lines[j].strip() == k.group("mark")
                    and k.group("mark")[0] == m.group("mark")[0] and len(k.group("mark")) >= len(m.group("mark")))

    def end_of(i: int, m) -> int | None:
        if lines[i][:1] != m.group("mark")[0]:                       # inside a note
            for j in range(i + 1, len(lines)):
                if closes(j, m) and lines[j][:1].isspace():
                    return j
                if lines[j].strip() and not lines[j][:1].isspace():
                    break
        j = next((j for j in range(i + 1, len(lines)) if closes(j, m)), None)
        if j is None:
            return None
        inside = lines[i + 1:j]
        if not any(starts_note(ln) or not ln.strip() for ln in inside):
            return j
        # Notes or paragraphs in between: code only when every mark at the
        # margin from here on has its partner.
        margin = [k for k in marks if k >= i and lines[k][:1] in "`~"]
        if i not in margin or j not in margin or len(margin) % 2:
            return j if i in margin and j not in margin and not any(map(starts_note, inside)) else None
        return None if any(i < k < j and marks[k].group("info").strip() for k in margin) else j

    out, i = [], 0
    while i < len(lines):
        m = marks.get(i)
        z = end_of(i, m) if m else None
        if m and z is None and lines[i][:1] in "`~":
            z = i
            while z + 1 < len(lines) and lines[z + 1].strip() and not starts_note(lines[z + 1]) \
                    and state_blocks.heading_level(lines[z + 1]) < 2:
                z += 1
        if z is not None:
            out.append((i, z))
            i = z
        i += 1
    return out


def _notes_in(body: str) -> tuple[str, list[str], list[state_blocks.Block]]:
    body = memory_entries.reattach_hidden_lines(body) or ""
    lines, blocks = state_blocks.parse(body)
    if "```" in body or "~~~" in body:
        # A blank or "# " line inside its code does not end a note.
        for a, z in code_spans(lines):
            k = next((k for k, b in enumerate(blocks) if b.start <= a <= b.end < z), None)
            if k is not None and not any(ln.strip() and not ln[:1].isspace() for ln in lines[a + 1:z + 1]):
                b = blocks[k]
                while z + 1 < len(lines) and state_blocks._is_block_line(lines[z + 1]) \
                        and not state_blocks._HEADING_RE.match(lines[z + 1]):
                    z += 1
                blocks[k] = state_blocks._make_block(lines, b.start, z, b.prefix)
    return body, lines, blocks


def _read_bytes(path: str) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return b""
    except OSError:
        return None


def plain_text(raw: bytes) -> str:
    from agent_os.utils.text_io import decode_lenient
    return decode_lenient(raw)[0].replace("\r\n", "\n").replace("\r", "\n")


def is_utf8(raw: bytes) -> bool:
    from agent_os.utils.text_io import decode_lenient
    return not decode_lenient(raw)[1]


def _newer(fields: dict[str, str]) -> bool:
    number = fields.get("format", "")
    return bool(number) and not (number.isdigit() and int(number) <= FORMAT)


def parse_page(raw: bytes | None, name: str, path: str) -> Page:
    from agent_os.utils.text_io import decode_lenient
    writable = raw is not None
    text = ""
    if raw is not None:
        text, fallbacks = decode_lenient(raw, path)
        if fallbacks:                          # not UTF-8. Windows reads it by a guessed code
            writable = False                   # page, so a clean result says nothing
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    head, fields, body = _header(text)
    if _newer(fields):
        writable = False
    body, lines, notes = _notes_in(body)
    return Page(name, path, raw, head, fields, body, writable, lines, notes)


def _note_file(workspace: str, place: str, file: str) -> str:
    """The path of a file of notes; ``place`` as in ``Table``."""
    return os.path.join(_home(workspace, place), file)


def _read_file(path: str) -> Page:
    return parse_page(_read_bytes(path), os.path.basename(path)[:-3], path)


def read_page(workspace: str, name: str) -> Page:
    """The tray, or a topic with the notes of all its files."""
    if name == TRAY:
        return _read_file(page_path(workspace, TRAY))
    path = os.path.join(topic_dir(workspace, name), "_topic.md")
    top = parse_page(_read_bytes(path), name, path)
    fields, body = (dict(top.fields), top.body) if top.head else _plain_topic(top.body)
    fields["title"] = fields.get("title") or name.replace("-", " ")
    names = _note_names(workspace, name)
    files = [_read_file(os.path.join(topic_dir(workspace, name), n)) for n in names or ()]
    lines: list[str] = []
    notes: list[state_blocks.Block] = []
    for f in files:
        notes += [replace(b, start=b.start + len(lines), end=b.end + len(lines)) for b in f.notes]
        lines += f.lines
    return Page(name, path, None if names is None else top.raw, top.head, fields, body,
                top.writable and names is not None, lines, _in_order(notes), files)


def _plain_topic(text: str) -> tuple[dict[str, str], str]:
    """A ``_topic.md`` without a header, as an agent writes it: ``(title and
    when, what else is there)``. Its one plain line says when to look there."""
    fields: dict[str, str] = {}
    rest = []
    for ln in text.split("\n"):
        said = re.sub(r"^(?:#{1,6}|[-*])\s+", "", ln.strip())
        m = re.match(r"(title|when)\s*[:：]\s*(.*)", said, re.I)
        key = m.group(1).lower() if m else "title" if state_blocks.heading_level(ln) else "when"
        if said and key not in fields:
            fields[key] = m.group(2) if m else said
        else:
            rest.append(ln)
    return fields, "\n".join(rest)


def _rank(b: state_blocks.Block) -> int:
    return 0 if b.fields.get("kind") == "rule" else 1 if b.fields.get("before") else 2


def _in_order(notes: list[state_blocks.Block]) -> list[state_blocks.Block]:
    """The order ``insert_notes`` gives a file: the user's rules, then notes
    that warn, the oldest first; then the rest, the newest first."""
    old = sorted(notes, key=lambda b: b.created or "")
    new = sorted(notes, key=lambda b: b.created or "", reverse=True)
    return [b for rank, those in ((0, old), (1, old), (2, new)) for b in those if _rank(b) == rank]


def read_history(workspace: str, name: str) -> Page:
    path = history_path(workspace, name)
    return parse_page(_read_bytes(path), name, path)


def _note_names(workspace: str, name: str) -> list[str] | None:
    """The note files in a topic's folder; None when it cannot be listed."""
    try:
        with os.scandir(topic_dir(workspace, name)) as it:
            return sorted(e.name for e in it if e.name.endswith(".md") and e.name[0] not in "_." and e.is_file())
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError:
        return None


def topic_names(workspace: str) -> list[str]:
    """Every folder with a ``_topic.md`` or a note in it, whatever its name. A
    leading ``_`` or ``.`` and ``history`` are not topics."""
    try:
        with os.scandir(topics_dir(workspace)) as it:
            names = sorted(e.name for e in it if _is_topic_name(e.name) and e.is_dir())
    except OSError:
        return []
    return [n for n in names if _is_topic(workspace, n)]


def _is_topic(workspace: str, name: str) -> bool:
    return os.path.isfile(os.path.join(topic_dir(workspace, name), "_topic.md")) \
        or _note_names(workspace, name) != []


def note_files(workspace: str) -> list[str]:
    """The path of every file that holds notes: the note files of every topic
    (not ``_topic.md``, not ``_list.md``), the tray and the history files.
    Everything that walks all notes uses this."""
    out = [os.path.join(topic_dir(workspace, t), n)
           for t in topic_names(workspace) for n in _note_names(workspace, t) or ()]
    tray = page_path(workspace, TRAY)
    return [*out, *([tray] if os.path.isfile(tray) else []),
            *(history_path(workspace, n) for n in _history_names(workspace))]


_told: set[str] = set()


def _tell_unconverted(workspace: str) -> None:
    """An agent may put a file beside the folders, and a page of an earlier
    build may be one that cannot be converted (``topic_pages``). Those are
    left alone."""
    folder = topics_dir(workspace)
    try:
        loose = {os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".md") and n[0] not in "_."}
    except OSError:
        return
    if loose - _told:
        _told.update(loose)
        logger.warning("%s holds %d files outside a topic folder; they are not converted and not read: %s",
                       folder, len(loose), ", ".join(sorted(map(os.path.basename, loose))[:10]))


def pages(workspace: str) -> list[Page]:
    return [read_page(workspace, n) for n in topic_names(workspace)]


def find_topic(workspace: str, name: str) -> str | None:
    """The topic an agent means by ``name``: a bare name, its folder, or a
    file in that folder."""
    parts = [p for p in (name or "").strip().strip("`").replace("\\", "/").split("/") if p]
    if len(parts) > 1 and parts[-1].endswith(".md") and parts[-2] != "topics":
        parts.pop()
    want = parts[-1].removesuffix(".md") if parts else ""
    if want in ("tray", TRAY):
        return TRAY
    return next((n for n in topic_names(workspace) if n.lower() == want.lower()), None)


def header_lines(title: str, when: str) -> list[str]:
    return ["---", f"format: {FORMAT}", f"title: {clean_label(title)}",
            f"when: {clean_label(when, 240)}".rstrip(), "---"]


def with_header_field(page: Page, key: str, value: str) -> list[str]:
    """The page's header with one field set; a page without one gets one."""
    head = list(page.head) or header_lines(page.title, page.when)
    at = next((i for i, ln in enumerate(head)
               if (m := _HEADER_KEY_RE.match(ln)) and m.group("key") == key), None)
    line = f"{key}: {clean_label(value, 240)}".rstrip()
    if at is not None:
        head[at] = line
    else:
        head.insert(len(head) - 1, line)
    return head


def insert_notes(body: str, new: list[list[str]]) -> str:
    """``body`` of the tray or a history file with ``new`` notes added. The
    user's rules lead, then come notes that warn, then the rest, newest first:
    a rule or a warning goes under the ones already leading. Lines already
    there keep their order."""
    if not new:
        return body
    body, lines, blocks = _notes_in(body)
    ranked = [(_rank(state_blocks.parse("\n".join(n))[1][0]), n) for n in new]
    rules, warnings, others = ([ln for r, n in ranked if r == want for ln in n] for want in range(3))
    if not blocks:                             # no note yet: after what is there
        parts = [p for p in (body.strip("\n"), "\n".join(rules + warnings + others)) if p]
        return "\n" + "\n\n".join(parts) + "\n"
    rules_at = rest_at = blocks[0].start
    for b in blocks:
        if _rank(b) == 2:
            break
        if _rank(b) == 0 and rules_at == rest_at:
            rules_at = b.end + 1
        rest_at = b.end + 1
    return "\n".join([*lines[:rules_at], *rules, *lines[rules_at:rest_at], *warnings, *others, *lines[rest_at:]])


def protection(b: state_blocks.Block) -> frozenset[tuple[str, str]]:
    """The labels that keep a note from being replaced or missed."""
    return frozenset((k, v) for k in ("kind", "before") if (v := b.fields.get(k))
                     and (k == "before" or v in ("rule", "decision")))


Key = tuple[str | None, str, frozenset[tuple[str, str]]]


def key(b: state_blocks.Block) -> Key:
    """What a caller names a note by when it takes it away: with its words and
    its protection, so a note someone changed meanwhile, or made a rule, is
    another note and stays."""
    return b.id, words(b), protection(b)


def remove_notes(body: str, gone_keys: set[Key]) -> str:
    """``body`` without the notes with these keys, nothing else changed."""
    body, lines, blocks = _notes_in(body)
    gone: set[int] = set()
    for b in blocks:
        if key(b) in gone_keys:
            gone.update(range(b.start, b.end + 1))
    if not gone:
        return body
    out: list[str] = []
    for i, ln in enumerate(lines):
        if i in gone:
            continue
        if not ln.strip() and i - 1 in gone and out and not out[-1].strip():
            continue                           # no double blank where a note stood
        out.append(ln)
    return "\n".join(out)


def replace_note(body: str, was: state_blocks.Block, new: list[str]) -> str:
    """``body`` with ``new`` in the place of the note ``was``. Raises
    ``Changed`` when that note does not stand there with the same ``key``."""
    body, lines, blocks = _notes_in(body)
    b = next((b for b in blocks if key(b) == key(was)), None)
    if b is None:
        raise Changed(f"note {was.id}")
    return "\n".join([*lines[:b.start], *new, *lines[b.end + 1:]])


# --- writing ---------------------------------------------------------------

_tls = threading.local()


class Journal:
    """What one change wrote, step by step, so that it alone can be undone."""

    def __init__(self):
        self.steps: list[tuple[str, bytes, bytes]] = []    # path, before, after; b"" = no file
        self.edited: list[str] = []                        # notes someone changed while they moved


@contextlib.contextmanager
def journal():
    """Every write of this thread until the end, as a ``Journal``."""
    _tls.journal = j = Journal()
    try:
        yield j
    finally:
        _tls.journal = None


def _noted(path: str, before: bytes, after: bytes) -> None:
    j = getattr(_tls, "journal", None)
    if j is not None:
        j.steps.append((path, before, after))


def _encoded(text: str, was: bytes) -> bytes:
    """``text`` as bytes, with the line endings (the more frequent ones, when
    mixed) and the byte order mark of ``was``."""
    crlf = was.count(b"\r\n")
    if crlf * 2 > was.count(b"\n"):
        text = text.replace("\n", "\r\n")
    return (codecs.BOM_UTF8 if was.startswith(codecs.BOM_UTF8) else b"") + text.encode("utf-8")


def _write_bytes(path: str, seen: bytes | None, data: bytes) -> None:
    """Put ``data`` in place of ``seen`` in one step. Raises ``Changed``."""
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        mark = _mark(os.stat(tmp))             # taken before anybody else can write to it
        for attempt in range(5):
            before = _mark_of(path)
            if _read_bytes(path) != seen:      # saved by someone meanwhile
                raise Changed(path)
            try:
                os.replace(tmp, path)
                _keep_mark(path, before, mark)
                return
            except PermissionError:            # Windows: open in another program for a moment
                if not memory_entries._IS_WINDOWS or attempt == 4:
                    raise
                time.sleep(0.05)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


def _replace(path: str, seen: bytes | None, text: str, attrib: dict | None = None) -> bool:
    """Write ``text`` (LF) when the file still holds ``seen`` (``b""`` = no
    file). False when there was nothing to change; line endings alone are no
    change. Raises ``Changed``."""
    from agent_os import history
    now = _read_bytes(path)
    if now is None or now != seen:
        raise Changed(path)
    data = text if not text or text.endswith("\n") else text + "\n"
    if is_utf8(now) and plain_text(now) == data:
        return False
    after = _encoded(data, now)
    with history.recording(path, attrib or history.ORBITAL_ATTRIB):
        _write_bytes(path, seen, after)
    _noted(path, now, after)
    return True


def _remove(path: str, seen: bytes | None, attrib: dict | None = None) -> None:
    """Delete the file when it still holds ``seen``. Raises ``Changed``."""
    from agent_os import history
    with history.recording(path, attrib or history.ORBITAL_ATTRIB):
        before = _mark_of(path)
        if seen is None or _read_bytes(path) != seen:
            raise Changed(path)
        os.remove(path)
    _keep_mark(path, before, None)
    _noted(path, seen, b"")
    with contextlib.suppress(OSError):         # a topic's folder leaves with its last file
        os.rmdir(os.path.dirname(path))


def _replace_bytes(path: str, seen: bytes, data: bytes) -> None:
    """Put back the exact bytes a file had. Raises ``Changed``."""
    from agent_os import history
    with history.recording(path, history.ORBITAL_ATTRIB):
        _write_bytes(path, seen, data)


def _retry(change):
    """Run ``change`` again from its first read when a file moved under it."""
    for attempt in range(5):
        try:
            return change()
        except Changed:
            if attempt == 4:
                raise


def write_page(page: Page, body: str, head: list[str] | None = None, attrib: dict | None = None) -> bool:
    """Write one file. For a note of a topic use ``change_note``."""
    if page.files is not None:
        raise ValueError(f"{page.name} is a folder; write one of its files")
    if not page.writable:
        raise ReadOnly(page.path)
    head = page.head if head is None else head
    return _replace(page.path, page.raw, "\n".join([*head, body]) if head else body, attrib)


_OLD_FILES = ("DECISIONS.md", "LESSONS.md")
_OLD_ARCHIVES = ("DECISIONS_ARCHIVE.md", "LESSONS_ARCHIVE.md")
_STATUS_FILES = ("PROJECT_STATE.md", "PROJECT_STATE_ARCHIVE.md")


def project_ids(workspace: str) -> set[str]:
    """Every id used anywhere in the project's memory."""
    with lock(workspace):
        out = set(table(workspace).ids)
    for f in (*_OLD_FILES, *_OLD_ARCHIVES, *_STATUS_FILES):
        raw = _read_bytes(os.path.join(orbital_dir(workspace), f))
        if raw:
            out |= memory_entries.archive_ids(raw.decode("utf-8", errors="replace"))
    return out


def stamp_notes(body: str, taken: set[str], *, today: str, prev: str | None = None,
                labels: dict[str, str] | None = None) -> str:
    """Give every note an id and dates. ``prev`` is the text before this write
    when it is known: a note whose hidden line the writer dropped gets it back
    by its bullet line, and a note whose words changed gets today as its
    ``touched`` date. ``labels`` go on notes that are new. ``taken`` grows."""
    body, lines, blocks = _notes_in(body)
    old = _notes_in(prev)[2] if prev else []
    old_by_id = {b.id: b for b in old if b.id}
    if old:
        # A line put between a note and its hidden line took that line over;
        # it goes back to the note whose words it belongs to.
        bare = {memory_entries._bullet_key(b) for b in blocks if not b.id}
        taken_over: set[int] = set()
        for b in blocks:
            was = old_by_id.get(b.id) if b.id else None
            key = memory_entries._bullet_key(was) if was else ""
            if was and key != memory_entries._bullet_key(b) and key in bare:
                taken_over.update(i for i in range(b.start + 1, b.end + 1)
                                  if memory_entries._is_comment_only(lines[i]))
        if taken_over:
            body, lines, blocks = _notes_in(
                "\n".join(ln for i, ln in enumerate(lines) if i not in taken_over))
    here = {b.id for b in blocks if b.id}
    lost: dict[str, list[state_blocks.Block]] = {}
    for b in old:
        if b.id and b.id not in here:
            lost.setdefault(memory_entries._bullet_key(b), []).append(b)
    used: set[str] = set()
    out, at = [], 0
    for b in blocks:
        out.extend(lines[at:b.start])
        at = b.end + 1
        note = b.lines
        before = old_by_id.get(b.id) if b.id else None
        if b.id and b.id in used:
            note, before = set_labels(note, {"id": memory_entries.new_entry_id(memory_entries._entry_title(b), taken)}), None
        elif not b.id:
            before = next(iter(lost.get(memory_entries._bullet_key(b), ())), None)
            if before is not None:
                lost[memory_entries._bullet_key(b)].remove(before)
                kept = state_blocks._COMMENT_RE.search(before.raw).group(0)
                note = [note[0], state_blocks.COMMENT_INDENT + kept, *note[1:]] if not b.has_comment else \
                    set_labels(note, {"id": before.id, "created": before.created or today})
            else:
                fresh = {"id": memory_entries.new_entry_id(memory_entries._entry_title(b), taken),
                         "created": b.created or today, "touched": b.fields.get("touched") or b.created or today}
                fresh.update({k: v for k, v in (labels or {}).items() if v and not b.fields.get(k)})
                note = set_labels(note, fresh)
        if before is not None and words(before) != words(note):
            note = set_labels(note, {"touched": today})
        eid = state_blocks.parse("\n".join(note))[1][0].id
        used.add(eid)
        taken.add(eid)
        out.extend(note)
    out.extend(lines[at:])
    return "\n".join(out)


def add_notes(workspace: str, name: str, notes: list[list[str]], *, attrib: dict | None = None,
              title: str = "", when: str = "", today: str | None = None, fresh: bool = True) -> list[str]:
    """Add notes to a topic, each as a file of its own, or to the tray. A
    topic that does not exist is made when ``title`` or ``when`` is given,
    under exactly ``name`` (``new_topic_name`` makes one). Returns the ids
    added, which differ from the ones given when an id is already used
    elsewhere on other words. A note already there is not added twice.
    ``fresh``: they are still to be compared with the other notes of the topic."""
    today = today or memory_entries._today()

    def new_in(page: Page) -> tuple[list[list[str]], list[str]]:
        if not page.writable:
            raise ReadOnly(page.path)
        here = {b.id: b for b in page.notes if b.id}
        taken = project_ids(workspace)
        new, ids = [], []
        for note in notes:
            b = state_blocks.parse("\n".join(note))[1][0]
            if b.id in here and words(here[b.id]) == words(b) and protection(b) <= protection(here[b.id]):
                ids.append(b.id)
                continue
            if b.id in here:
                note = set_labels(note, {"id": None})
            done = stamp_notes("\n".join(note), taken, today=today).split("\n")
            new.append(done)
            ids.append(state_blocks.parse("\n".join(done))[1][0].id)
        return new, ids

    def to_tray() -> list[str]:
        page = read_page(workspace, TRAY)
        new, ids = new_in(page)
        if new:
            head = page.head if page.raw else ["---", f"format: {FORMAT}", "title: Not sorted yet", "---"]
            write_page(page, insert_notes(page.body, new), head, attrib)
        return ids

    def to_file(note: list[str]) -> None:
        folder = topic_dir(workspace, name)
        eid = state_blocks.parse("\n".join(note))[1][0].id
        taken = {n[:-3].lower() for n in os.listdir(folder) if n.endswith(".md")}
        own = eid if valid_name(eid) and eid not in taken else new_topic_name(eid, eid, taken)
        _replace(os.path.join(folder, f"{own}.md"), b"", "\n".join(note), attrib)

    with lock(workspace):
        if name == TRAY:
            ids = _retry(to_tray)
        else:
            page = read_page(workspace, name)
            if not page.exists and page.readable:
                if not title and not when:
                    raise FileNotFoundError(page.path)
                _replace(page.path, page.raw, "\n".join(header_lines(title or page.title, when)), attrib)
            new, ids = new_in(page)
            for note in new:
                _retry(lambda: to_file(note))
        _rebuild(workspace, [name], fresh=fresh)
        return ids


def add_history(workspace: str, name: str, notes: list[list[str]], *, title: str = "",
                attrib: dict | None = None) -> None:
    """Append replaced notes to the topic's history, newest first. A note that
    is there already with the same words is skipped."""
    def change():
        page = read_history(workspace, name)
        if not page.writable:
            raise ReadOnly(page.path)
        here = {(b.id, words(b)) for b in page.notes}
        fresh = [n for n in notes
                 if (state_blocks.parse("\n".join(n))[1][0].id, words(n)) not in here]
        head = page.head if page.raw else [
            "---", f"format: {FORMAT}", f"title: {clean_label('Replaced notes: ' + (title or name))}", "---"]
        if fresh:
            write_page(page, insert_notes(page.body, fresh), head, attrib)
    with lock(workspace):
        _retry(change)
        _rebuild(workspace, [_HISTORY + name])


def still_there(here: list[state_blocks.Block], keys: set[Key]) -> bool:
    """Does any of the notes ``keys`` still stand ``here``? One that has other
    words or protection now is not taken away; a journalled change is told about it."""
    j = getattr(_tls, "journal", None)
    if j is not None:
        ids, there = {k[0] for k in keys if k[0]}, {key(b) for b in here}
        j.edited += [b.id for b in here if b.id in ids and key(b) not in keys
                     and not any(k in there for k in keys if k[0] == b.id)]
    return any(key(b) in keys for b in here)


def drop_notes(workspace: str, name: str, notes, *, attrib: dict | None = None) -> None:
    """Take notes off a topic or the tray; they must already be written
    elsewhere. A note file with nothing or only headings left is removed, one
    with other text stays. A topic whose last note leaves is removed with its folder."""
    with lock(workspace):
        _drop(workspace, name, {key(b) for b in notes}, attrib)
        _rebuild(workspace, [name])


def _drop(workspace: str, name: str, keys: set[Key], attrib: dict | None = None,
          only: str | None = None) -> None:
    """``only``: the one file to take them from."""
    def change() -> bool:
        page = read_page(workspace, name)
        if not still_there(page.notes, keys):
            return False
        holding = [f for f in page.parts if any(key(b) in keys for b in f.notes) and only in (None, f.path)]
        for f in (page, *holding):
            if not f.writable:
                raise ReadOnly(f.path)
        for f in holding:
            body = remove_notes(f.body, keys)
            if any(ln.strip() and (name == TRAY or not state_blocks.heading_level(ln)) for ln in body.split("\n")):
                write_page(f, body, attrib=attrib)
            else:
                _remove(f.path, f.raw, attrib)
        return bool(holding)

    def close() -> None:
        page = read_page(workspace, name)
        if page.files or not page.readable or page.body.strip():
            return
        folder = topic_dir(workspace, name)
        built = sorted(n for n in os.listdir(folder) if is_built(n)) if os.path.isdir(folder) else []
        for path in (*(os.path.join(folder, n) for n in built), page.path):
            raw = _read_bytes(path)
            if raw:
                _remove(path, raw, attrib)
    if _retry(change) and name != TRAY:
        _retry(close)


def change_note(workspace: str, name: str, was: state_blocks.Block, new: list[str], *,
                attrib: dict | None = None) -> None:
    """Put ``new`` in the place of the note ``was``, in its file. Raises
    ``Changed`` when no file of the topic holds ``was`` with the same ``key``."""
    change_notes(workspace, name, [(was, new)], attrib=attrib)


def change_notes(workspace: str, name: str, changes, *, attrib: dict | None = None) -> None:
    """``change_note`` for several ``(was, new)``, the topic read once."""
    def change():
        page = read_page(workspace, name)
        if not page.writable:
            raise ReadOnly(page.path)
        holding: dict[Key, Page] = {}
        for b, f in zip(page.notes, page.files_of(page.notes)):
            holding.setdefault(key(b), f)
        bodies: dict[str, tuple[Page, str]] = {}
        for was, new in changes:
            f = holding.get(key(was))
            if f is None:
                raise Changed(f"note {was.id}")
            bodies[f.path] = f, replace_note(bodies.get(f.path, (f, f.body))[1], was, new)
        for f, body in bodies.values():
            write_page(f, body, attrib=attrib)
    with lock(workspace):
        _retry(change)
        _rebuild(workspace, [name])


def locate(workspace: str, ids) -> dict[str, tuple[str, state_blocks.Block]]:
    """``id -> (topic, note)`` for notes of topics and in the tray, read from
    the file that holds them."""
    out: dict[str, tuple[str, state_blocks.Block]] = {}
    with lock(workspace):
        for eid in ids:
            for k in table(workspace).live(eid):
                b = next((b for b in _read_file(_note_file(workspace, k.place, k.file)).notes if b.id == eid), None)
                if b is not None:
                    out.setdefault(eid, (k.place, b))
    return out


def retire(workspace: str, eid: str, *, replaced_by: str = "", today: str | None = None,
           attrib: dict | None = None) -> bool:
    """Move one note from its topic to that topic's history. The bookkeeping
    names it meanwhile, so that ``reconcile`` can finish a stopped move: the
    files alone look the same when the user took the note back from history.
    False when it is in no topic, or its file or the history cannot be written."""
    today = today or memory_entries._today()
    with lock(workspace):
        found = locate(workspace, [eid]).get(eid)
        if found is None:
            return False
        name, _b = found
        page = read_page(workspace, name)
        b = next((b for b in page.notes if b.id == eid), None)
        if b is None or not (page.writable and page.file_of(b).writable and read_history(workspace, name).writable):
            return False
        note = set_labels(b.lines, {"retired": today, "replaced_by": replaced_by or None})
        update_state(workspace, retiring=eid)
        add_history(workspace, name, [note], title=page.title, attrib=attrib)
        drop_notes(workspace, name, [b], attrib=attrib)
        update_state(workspace, retiring=None)
        return True


def _finish_retire(workspace: str) -> None:
    eid = read_state(workspace).get("retiring")
    if not eid:
        return
    name, b = locate(workspace, [eid]).get(eid, ("", None))
    if b is not None and key(b) in map(key, read_history(workspace, name).notes):
        drop_notes(workspace, name, [b])
    update_state(workspace, retiring=None)


def drop_history(workspace: str, name: str, notes) -> None:
    """Take notes off a history file; they must already be written elsewhere.
    The file goes with its last one, unless a person wrote something there."""
    keys = {key(b) for b in notes}

    def change():
        page = read_history(workspace, name)
        if not any(key(b) in keys for b in page.notes):
            return
        if not page.writable:
            raise ReadOnly(page.path)
        rest = remove_notes(page.body, keys)
        if rest.strip():
            write_page(page, rest)
        else:
            _remove(page.path, page.raw)
    with lock(workspace):
        _retry(change)
        _rebuild(workspace, [_HISTORY + name])


def _one_history(workspace: str) -> None:
    """A stopped join left a topic's replaced notes in two history files: they
    stay in the one whose topic is still there."""
    live, seen = topic_names(workspace), set()
    for name in sorted(_history_names(workspace), key=lambda n: (n not in live, n)):
        page = read_history(workspace, name)
        twice = [b for b in page.notes if b.id and key(b) in seen]
        seen.update(map(key, page.notes))
        if twice and page.writable:
            drop_history(workspace, name, twice)


# --- the list of a topic ---------------------------------------------------

def _first_line(b: state_blocks.Block) -> str:
    return b.content_lines[0][len(b.prefix):].strip() if b.content_lines else ""


def list_line(b: state_blocks.Block, target: str) -> str:
    """One note in a list. A rule of the user is never cut: its other lines
    stand under the first. ``target`` "": without the link."""
    first = _first_line(b)
    target = f" → `{target}`" if target else ""
    if _rank(b):
        return f"- {clean_label(first, LIST_LINE_CHARS)}{target}"
    under = [ln.rstrip() if ln[:1].isspace() else "  " + ln.rstrip() for ln in b.content_lines[1:] if ln.strip()]
    return "\n".join([f"- {clean_label(first, len(first))}{target}", *under])


def _other_rows(page: Page, before: str) -> list[str]:
    """A line per note file with text and no bullet: it would be hidden
    otherwise. One that cannot be read keeps the line it had."""
    rows = []
    for f in page.files or ():
        if f.notes or (f.readable and not state_blocks._COMMENT_RE.sub("", f.text).strip()):
            continue
        end = f"→ `{f.name}.md`"
        first = next((ln for ln in f.body.split("\n") if ln.strip()), "")
        said = clean_label(re.sub(r"^\s*(?:#{1,6}|[*+])\s+", "", first), LIST_LINE_CHARS)
        had = next((ln for ln in before.split("\n") if ln.endswith(end)), None) if not f.readable else None
        rows.append(had or f"- {said or f.name.replace('-', ' ')} {end}")
    return rows


# --- what Orbital remembers of all notes -----------------------------------

_HISTORY = "history/"
_OLD = "old/"
_LOOSE = "."
_KNOWN_LABELS = ("kind", "before", "also", "source", "split_from")

Mark = tuple[int, int]             # a file's change time and size

#: What Orbital itself wrote, by file: the mark it found there and the one it
#: left, None for no file. Kept until the table has taken the write in.
_wrote: dict[str, tuple[Mark | None, Mark | None]] = {}


def _mark(st: os.stat_result) -> Mark:
    return st.st_mtime_ns, st.st_size


def _mark_of(path: str) -> Mark | None:
    try:
        return _mark(os.stat(path))
    except OSError:
        return None


def _keep_mark(path: str, before: Mark | None, after: Mark | None) -> None:
    was = _wrote.get(_real(path))
    _wrote[_real(path)] = (was[0] if was and was[1] == before else before, after)


def _real(path: str) -> str:
    folder, name = os.path.split(path)
    return os.path.join(os.path.realpath(folder), name)


def said_hash(said: str) -> str:
    """``words`` in a short form, for comparing."""
    return hashlib.sha1(said.encode("utf-8", "surrogatepass")).hexdigest()[:20]


@dataclass(frozen=True, slots=True)
class Known:
    """What is remembered of one note."""
    id: str | None
    place: str
    file: str                      # its name
    said: str                      # ``said_hash`` of its words
    first: str                     # its first line
    line: str                      # the same, as an agent's quote of it is compared
    labels: dict[str, str]

    @property
    def path(self) -> tuple[str, str]:
        return self.place, self.file


@dataclass
class Shelf:
    """What is remembered of one topic, the tray or a history file."""
    name: str
    title: str
    when: str
    readable: bool
    writable: bool
    exists: bool
    newer: bool                    # made by a later version
    whole: bool                    # every file could be opened
    notes: list[Known]
    plain: bool = False            # holds notes only, in files that can be written
    ordered: bool = True           # every note has an id of its own, the header is complete
    day: str = ""                  # the newest day a note was made or changed
    parts: dict[str, str] = field(default_factory=dict)           # the parts with notes: name -> when
    lists: dict[str, list[str]] = field(default_factory=dict)     # the rows of its own notes, by list file
    loads: dict[str, float] = field(default_factory=dict)         # tokens of the rows that can be divided,
    #                                                               by part; "" are the ones without a part
    points: list[tuple[str, int, str, str]] = field(default_factory=list)   # (another topic, the note's rank and day,
    #                                                                          the row there)
    size: float = 0.0              # of its first list without the notes of other topics, in tokens


def _home(workspace: str, place: str) -> str:
    """The folder with the files of ``place``."""
    if place.startswith(_OLD):
        return orbital_dir(workspace)
    if place.startswith(_HISTORY):
        return os.path.join(topics_dir(workspace), "history")
    return topics_dir(workspace) if place in (TRAY, _LOOSE) else topic_dir(workspace, place)


def _marks(workspace: str, place: str) -> dict[str, Mark]:
    """The fingerprint of a place: name, change time and size of its files. Of
    a topic also those in folders inside it, where a note may be put by
    mistake. Opens no file."""
    home = _home(workspace, place)
    if place == TRAY or "/" in place:
        file = f"{place.rpartition('/')[2]}.md"
        mark = _mark_of(os.path.join(home, file))
        return {file: mark} if mark else {}
    out: dict[str, Mark] = {}

    def walk(folder: str, before: str) -> None:
        with os.scandir(folder) as it:
            for e in it:
                with contextlib.suppress(OSError):
                    if e.name.endswith(".md") and e.is_file():
                        if place != _LOOSE or e.name != f"{TRAY}.md":
                            out[before + e.name] = _mark(e.stat())
                    elif place != _LOOSE and e.name[0] != "." and e.is_dir(follow_symlinks=False):
                        walk(e.path, f"{before}{e.name}/")
    try:
        walk(home, "")
    except (FileNotFoundError, NotADirectoryError):
        pass
    except OSError:                                # it is there and cannot be listed
        out[""] = (0, 0)
    return out


def place_of(workspace: str, path: str) -> str | None:
    """The place a file of the memory belongs to."""
    parts = os.path.relpath(path, topics_dir(workspace)).split(os.sep)
    if parts[0] == "history" and len(parts) == 2:
        return _HISTORY + parts[1].removesuffix(".md")
    return TRAY if parts == [f"{TRAY}.md"] else parts[0] if len(parts) > 1 and _is_topic_name(parts[0]) else None


class Table:
    """All notes of one project, by where they stand: ``places`` are the
    topics, the tray (``_tray``), a history file (``history/<topic>``), one of
    the four old files (``old/<name>``) and the loose files beside the topics
    (``.``). Used with ``lock`` held."""

    def __init__(self, workspace: str):
        self.workspace = workspace
        self.marks: dict[str, dict[str, Mark]] = {}
        self.shelves: dict[str, Shelf] = {}
        self.ids: dict[str, list[Known]] = {}
        self.said: dict[str, list[Known]] = {}
        self.by_others: set[str] = set()       # written by someone else and not taken in by a record yet
        self.unlisted: set[str] = set()        # topics whose list is not built yet from what was read
        self.came: list[tuple[str, str, bool]] = []      # (topic, id new there, was it in another topic)

    def places(self) -> list[str]:
        root = topics_dir(self.workspace)
        try:
            with os.scandir(root) as it:
                names = [e.name for e in it if _is_topic_name(e.name) and e.is_dir()]
        except OSError:
            names = []
        return [*sorted(names), TRAY, _LOOSE, *(_HISTORY + n for n in _history_names(self.workspace)),
                *(_OLD + f[:-3] for f in (*_OLD_FILES, *_OLD_ARCHIVES))]

    def changed(self) -> list[str]:
        """The places with a file that is not as it was taken in. Lists the
        folders and opens nothing."""
        out = set(self.by_others)
        for p in {*self.places(), *self.marks}:
            now, was = _marks(self.workspace, p), self.marks.get(p, {})
            if (p == _LOOSE or p.startswith(_OLD)) and now != was and self._ours(p, was, now):
                self.marks[p] = now
            elif now != was:
                out.add(p)
        return sorted(out)

    def _ours(self, place: str, was: dict, now: dict) -> bool:
        """Did Orbital itself make every difference between the two?"""
        home = os.path.realpath(_home(self.workspace, place))
        did = [_wrote.pop(os.path.join(home, *f.split("/")), None) == (was.get(f), now.get(f))
               for f in {*was, *now} if was.get(f) != now.get(f)]
        return all(did)

    def accept(self, places) -> None:
        """What others wrote there until now is being taken in."""
        for p in places:
            self.read(p)
            self.by_others.discard(p)

    def read(self, place: str) -> bool:
        """Take in a place as it is on disk. False when no file there changed
        since the last time, which is seen without opening one."""
        was, now = self.marks.get(place, {}), _marks(self.workspace, place)
        if now == was:
            return False
        if not self._ours(place, was, now):
            self.by_others.add(place)
        self.marks[place] = now
        if not now:
            del self.marks[place]
        if place != _LOOSE and not place.startswith(_OLD):
            shelf = _shelf(self.workspace, place) if now else None
            if shelf and not shelf.whole:
                now["?"] = (0, 0)              # a file could not be opened just now: looked at again
            self._put(place, shelf)
        return True

    def _put(self, place: str, shelf: Shelf | None) -> None:
        old = self.shelves.pop(place, None)
        self.unlisted.add(place.removeprefix(_HISTORY))
        self.unlisted.update(other for s in (old, shelf) if s for other, *_ in s.points)
        for k in old.notes if old else ():
            for by, name in ((self.ids, k.id), (self.said, k.said)):
                if name:
                    by[name].remove(k)
                    if not by[name]:
                        del by[name]
        if shelf is None:
            return
        had = {k.id for k in old.notes} if old else ()
        self.shelves[place] = shelf
        for k in shelf.notes:
            others = self.ids.get(k.id, ())
            if k.id and k.id not in had and place != TRAY and not place.startswith(_HISTORY):
                self.came.append((place, k.id, any(o.place != TRAY for o in others)))
        for k in shelf.notes:
            if k.id:
                self.ids.setdefault(k.id, []).append(k)
            self.said.setdefault(k.said, []).append(k)

    def topics(self) -> list[Shelf]:
        return [self.shelves[n] for n in sorted(self.shelves) if n != TRAY and not n.startswith(_HISTORY)]

    def live(self, eid: str | None = None, said: str | None = None) -> list[Known]:
        """The notes of topics and the tray with this id, or these words, in
        the order of the topics, the tray last."""
        found = self.ids.get(eid, ()) if said is None else self.said.get(said_hash(said), ())
        return sorted((k for k in found if not k.place.startswith(_HISTORY)), key=lambda k: (k.place == TRAY, k.path))

    def notes(self):
        """Every note of topics, the tray and history."""
        for shelf in self.shelves.values():
            yield from shelf.notes


_tables: dict[str, Table] = {}


def table(workspace: str) -> Table:
    """The project's table; built from its files when there is none yet."""
    key = os.path.realpath(workspace)
    with lock(workspace):
        if key not in _tables:
            t = Table(workspace)
            for p in t.places():
                t.read(p)
            t.came.clear()
            _tables[key] = t
        return _tables[key]


def standing(workspace: str, said: str) -> list[Known]:
    """The notes of topics and the tray that have these words, seen in their
    files: a note may be left out because of one of them."""
    with lock(workspace):
        return [k for k in table(workspace).live(said=said)
                if any(words(b) == said for b in _read_file(_note_file(workspace, *k.path)).notes)]


def _shelf(workspace: str, place: str) -> Shelf | None:
    """A place read from its files; None when it is no topic."""
    if place.startswith(_HISTORY):
        page = read_history(workspace, place[len(_HISTORY):])
    elif place != TRAY and not _is_topic(workspace, place):
        return None
    else:
        page = read_page(workspace, place)
    files = page.files_of(page.notes)
    known = [Known(b.id, place, os.path.basename(f.path), said_hash(words(b)), _first_line(b),
                   memory_entries._bullet_key(b),
                   {k: v for k in _KNOWN_LABELS if (v := b.fields.get(k))}) for b, f in zip(page.notes, files)]
    shelf = Shelf(place, page.title, page.when, page.readable, page.writable, page.exists, _newer(page.fields),
                  page.readable and all(f.readable for f in page.files or ()), known,
                  day=max((b.fields.get("touched") or b.created or "" for b in page.notes), default=""))
    if place.startswith(_HISTORY):
        return shelf
    ids = [[b.id for b in f.notes] for f in page.parts if f.writable]
    shelf.ordered = not page.writable or (
        all(None not in x and len(set(x)) == len(x) for x in ids) and (place == TRAY or not _lacks(page)))
    for b, f in zip(page.notes, files):
        at = "" if place == TRAY else f"{place}/"
        shelf.points += [(other, _rank(b), b.fields.get("touched") or b.created or "",
                          list_line(b, f"../{at}{os.path.basename(f.path)}"))
                         for other in split_ids(b.fields.get("also")) if other != place]
    if place != TRAY:
        shelf.plain = not page.body.strip() and all(f.writable and not _other_text(f) for f in page.files or ())
        _divide_rows(shelf, page, files)
    return shelf


def parts_of(page: Page) -> dict[str, str]:
    """The parts the header of a topic names: ``name -> when``."""
    return {k[5:]: v for k, v in page.fields.items() if k.startswith("list-") and valid_name(k[5:]) and v}


def _divide_rows(shelf: Shelf, page: Page, files: list[Page]) -> None:
    """The rows of each list of a topic. The user's rules, the notes that warn,
    the parts and the notes without a part stand in the first list, in this order."""
    known = parts_of(page)
    rules, rest, by_part = [], [], {}
    for b, f in zip(page.notes, files):
        part = b.fields.get("part", "") if _rank(b) == 2 else ""
        part = part if part in known else ""
        row = list_line(b, os.path.basename(f.path))
        (by_part.setdefault(part, []) if part else rest if _rank(b) == 2 else rules).append(row)
        if _rank(b) == 2 and b.id and f.writable:
            shelf.loads[part] = shelf.loads.get(part, 0.0) + memory_entries.est_tokens(row + "\n")
    shelf.parts = {p: when for p, when in known.items() if p in by_part}
    before = "\n".join(plain_text(_read_bytes(os.path.join(os.path.dirname(page.path), n)) or b"") for n in sorted(
        {"_list.md", *(f"_list-{p}.md" for p in known)})) if any(not f.readable for f in page.files or ()) else ""
    lines = [part_line(p, when, len(by_part[p])) for p, when in shelf.parts.items()]
    shelf.lists = {"_list.md": [*rules, *lines, *rest, *_other_rows(page, before)],
                   **{f"_list-{p}.md": list(map(_star, by_part[p])) for p in shelf.parts}}


def _star(row: str) -> str:
    """A row of a list the build before parts does not know: it takes every
    ``- `` line there for a note put in the wrong place, and moves it."""
    return "* " + row.removeprefix("- ")


def part_line(part: str, when: str, n: int) -> str:
    return f"- {when.rstrip('.。;；')} ({n} note{'s' if n != 1 else ''}). → `_list-{part}.md`"


def _other_text(f: Page) -> bool:
    """Does the file hold text somebody wrote outside its notes?"""
    body = remove_notes(f.body, set(map(key, f.notes)))
    return any(ln.strip() and not state_blocks.heading_level(ln) for ln in body.split("\n"))


def _write_lists(workspace: str, shelf: Shelf) -> None:
    """Build the lists of a topic. The first one also has the notes of other
    topics that name it in ``also``: the user's rules, always, then as many as
    fit, the ones that warn first and the newest first. And where its replaced
    notes are."""
    t = table(workspace)
    if not shelf.readable or shelf.newer:
        return
    own, end = shelf.lists["_list.md"], []
    if os.path.isfile(history_path(workspace, shelf.name)):
        end.append(f"- Replaced notes of this topic → `../history/{shelf.name}.md`")
    named = sorted(((-rank, day, row) for s in t.shelves.values() for other, rank, day, row in s.points
                    if other == shelf.name), reverse=True)
    also, rules = [row for _rank, _day, row in named], sum(not rank for rank, _day, _row in named)

    def size(rows: list[str]) -> float:
        return memory_entries.est_tokens("".join(row + "\n" for row in rows))

    def rest(n: int) -> str:
        # No "- ": it would be taken for a note somebody put in the list.
        return f'* Not shown here: {n} more from other topics; find them with grep "also:.*{shelf.name}" in the topics folder'
    shelf.size = size([*own, *end])
    room = LIST_TOKENS - shelf.size
    if size(also) > room:
        room -= size([rest(len(also))])
        fit = max(rules, sum(used <= room for used in itertools.accumulate(size([row]) for row in also)))
        also, end = also[:fit], [*end, rest(len(also) - fit)] if fit < len(also) else end
    first = [*own, *also, *end]
    texts = {n: "\n".join(rows) for n, rows in {**shelf.lists, "_list.md": first or ["- No notes yet."]}.items()}
    marks, folder = t.marks[shelf.name], topic_dir(workspace, shelf.name)
    # The parts first: the first list never names one that is not there.
    for name in sorted({*texts, *(n for n in marks if "/" not in n and is_built(n))}, key=lambda n: (n == "_list.md", n)):
        path = os.path.join(folder, name)
        try:
            if name not in texts:
                if _only_links(path):              # else somebody wrote there; ``absorb`` takes it in
                    _remove(path, _read_bytes(path))
                    del marks[name]
                    _wrote.pop(_real(path), None)
            elif _replace(path, _read_bytes(path), texts[name]):
                marks[name] = _wrote.pop(_real(path))[1]
        except Changed:
            continue                               # its mark differs, so the next look finds it


def _only_links(path: str) -> bool:
    """Does the file hold nothing but lines Orbital builds?"""
    return all(re.search(r"→ `[^`]+\.md`\s*$", ln) for ln in plain_text(_read_bytes(path) or b"\0").split("\n") if ln.strip())


def is_rebuilt(workspace: str, path: str) -> bool:
    """Is the file at ``path`` a list that is written whole with every change?"""
    folder, name = os.path.split(path)
    if path == all_path(workspace):
        return any(MORE_TOPICS in ln for ln in _within_limit(workspace, topic_lines(workspace)))
    shelf = table(workspace).shelves.get(os.path.basename(folder)) if os.path.dirname(folder) == topics_dir(workspace) else None
    return bool(shelf) and name in shelf.lists


def _rebuild(workspace: str, places, *, fresh: bool = True) -> None:
    """Take in the named places, and build the lists that changed with them.
    A place that did not change is not opened. A note that is new in a topic
    waits for the comparing job, unless ``fresh`` is False or another topic
    had it and it was compared there."""
    t = table(workspace)
    for p in places:
        t.read(p)
    while t.unlisted:
        name = min(t.unlisted)
        if name != TRAY and name in t.shelves:
            _write_lists(workspace, t.shelves[name])
        t.unlisted.discard(name)
    came, t.came = t.came, []
    was_waiting = read_state(workspace).get("fresh") or {}
    pool = {i for ids in was_waiting.values() for i in ids}
    waiting = dict(was_waiting)
    for p in dict.fromkeys([*places, *(p for p, _i, _known in came)]):
        here = {k.id for k in t.shelves[p].notes} if p in t.shelves else ()
        ids = [i for i in waiting.pop(p, ()) if i in here]
        ids += [i for q, i, known in came if q == p and i in here and i not in ids and (i in pool if known else fresh)]
        if ids:
            waiting[p] = ids
    if waiting != was_waiting:
        update_state(workspace, fresh=waiting or None)


def refresh(workspace: str, places=(), *, fresh: bool = True) -> bool:
    """Bring the named topics in order after a write: ids for new notes,
    complete headers, one id per note and one copy of it, the lists that
    changed, the index. Opens the notes of no other topic, unless one of them
    has the same id. ``fresh``: see ``_rebuild``. True when the index changed."""
    with lock(workspace):
        t = table(workspace)
        places = list(dict.fromkeys(places))
        if _LOOSE in places:
            _tell_unconverted(workspace)
        _rebuild(workspace, places, fresh=fresh)
        lacking = [p for p in places if p in t.shelves and not t.shelves[p].ordered]
        for p in lacking:
            stamp_page(workspace, p)
            if p != TRAY:
                with contextlib.suppress(Changed):     # the next pass sees the new text
                    _complete_header(workspace, p)
        _rebuild(workspace, lacking, fresh=fresh)
        _rebuild(workspace, _one_id_each(workspace, places), fresh=fresh)
        return _write_index(workspace)


# --- the index -------------------------------------------------------------

def split_index(text: str | None) -> tuple[str, list[str]]:
    """``(key files part, lines between the markers)``. An older Orbital cuts
    this file from the end, so a missing end marker means "to the end"."""
    lines = (text or "").split("\n")
    a = next((i for i, ln in enumerate(lines) if _OPEN_RE.match(ln)), None)
    b = next((i for i, ln in enumerate(lines) if _CLOSE_RE.match(ln) and (a is None or i > a)), None)
    if a is None:
        key, region = [ln for i, ln in enumerate(lines) if i != b], []
    else:
        end = b if b is not None else len(lines)
        key, region = lines[:a] + lines[end + 1:], lines[a + 1:end]
    key = [ln for ln in key if not _TOPIC_LINE_RE.search(ln) and not _FIXED_LINE_RE.match(ln)]
    return "\n".join(key).rstrip("\n"), region


def _topic_line(page: Shelf) -> str:
    when = clean_label(page.when, 240).rstrip(".。;；")
    return f"- {when}. → `{rel_page(page.name)}`"


def index_tokens(workspace: str, lines: list[str]) -> float:
    """The size of index lines as an agent sees them, under their heading."""
    return memory_entries.est_tokens(as_shown("\n".join([TOPICS_HEADING, *lines]), workspace))


def topic_lines(workspace: str, prev: list[str] = ()) -> dict[str, str]:
    """The full line of every topic. A topic that cannot be read keeps the one
    it had in ``prev``. Every limit of the index is measured on these lines,
    never on what is shown of them."""
    kept = {m.group("name"): ln for ln in prev if (m := _TOPIC_LINE_RE.search(ln))}
    with lock(workspace):
        return {p.name: _topic_line(p) if p.readable else kept.get(p.name) or f"- {p.title}. → `{rel_page(p.name)}`"
                for p in table(workspace).topics() if p.exists or not p.readable}


def _within_limit(workspace: str, full: dict[str, str]) -> list[str]:
    """The topic lines the index shows. Over the limit the topics unchanged
    longest keep their title only; when that is not enough they leave, and the
    last line says where all of them stand."""
    lines, size = dict(full), index_tokens(workspace, list(full.values()))
    if len(lines) <= INDEX_LINES and size <= INDEX_TOKENS:
        return list(lines.values())
    shelves = table(workspace).shelves
    oldest = sorted(lines, key=lambda n: (shelves[n].day, n))

    def cost(line: str) -> float:
        return memory_entries.est_tokens(as_shown(line + "\n", workspace))
    for n in oldest:
        if size <= INDEX_TOKENS:
            break
        short = f"- {clean_label(shelves[n].title).rstrip('.。;；')}. → `{rel_page(n)}`"
        if cost(short) < cost(lines[n]):
            size += cost(short) - cost(lines[n])
            lines[n] = short
    if len(lines) <= INDEX_LINES and size <= INDEX_TOKENS:
        return list(lines.values())

    def pointer(n: int) -> str:
        return f"- {n} more topic{'s' if n != 1 else ''}. {MORE_TOPICS} `orbital/topics/_all.md`"
    room = INDEX_TOKENS - cost(pointer(len(lines)))
    gone = 0
    for n in oldest:
        if len(lines) < INDEX_LINES and size <= room:
            break
        size -= cost(lines.pop(n))
        gone += 1
    return [*lines.values(), pointer(gone)]


def _history_names(workspace: str) -> list[str]:
    try:
        return sorted(n[:-3] for n in os.listdir(os.path.join(topics_dir(workspace), "history"))
                      if n.endswith(".md") and n[0] != ".")
    except OSError:
        return []


def build_region(workspace: str, prev: list[str]) -> list[str]:
    """The topic part of the index, markers included."""
    t = table(workspace)
    rows = _within_limit(workspace, topic_lines(workspace, prev))
    if TRAY in t.shelves and t.shelves[TRAY].notes:
        rows += ["", TRAY_HEADING]
        rows += [f"- {memory_entries._cut_line(k.first, _TRAY_HEADLINE_TOKENS)}" for k in t.shelves[TRAY].notes]
    alone = [n for n in _history_names(workspace) if n not in t.shelves]
    if alone:
        rows += ["", f"{HISTORY_LINE} " + ", ".join(f"`{rel_page('history/' + n)}`" for n in alone)]
    return [TOPICS_OPEN, TOPICS_HEADING, *(rows or ["- No topics yet."]), TOPICS_CLOSE]


def _write_index(workspace: str) -> bool:
    """Rebuild the topic part of INDEX.md, and ``_all.md`` while it is needed.
    A line a person put between the markers moves to the part above."""
    def change():
        path = index_path(workspace)
        raw = _read_bytes(path)
        page = parse_page(raw, "INDEX", path)
        # The old header line says decisions and lessons have files of their own.
        key, prev = split_index(memory_entries.strip_format_header(page.text))
        state = read_state(workspace)
        region = build_region(workspace, prev)
        # The full list first: the index never names one that is not there.
        whole = all_path(workspace)
        seen = _read_bytes(whole) if os.path.exists(whole) else b""
        cut = any(MORE_TOPICS in ln for ln in region)
        if cut and seen is not None:
            _replace(whole, seen, "\n".join(map(_star, topic_lines(workspace, prev).values())))
        if raw is None:
            return False
        if raw and not page.writable:
            logger.warning("%s is not valid text; the topic lines were not rebuilt", path)
            return False
        ours = set(state.get("region") or [])
        if ours:
            foreign = [ln for ln in prev if ln.strip() and ln not in region
                       and not any(o.startswith(ln) for o in ours)      # ours, or ours cut short
                       and not _TOPIC_LINE_RE.search(ln) and not _FIXED_LINE_RE.match(ln)
                       and not ln.startswith("[...")]
            if foreign:
                key = key + "\n" + "\n".join(foreign)
        if not key.strip():
            key = "# INDEX"
        done = _replace(path, raw, key.rstrip("\n") + "\n\n" + "\n".join(region))
        if not cut and seen and _only_links(whole):
            _remove(whole, seen)
        if state.get("region") != region:
            update_state(workspace, region=region)
        return done
    return _retry(change)


# --- Orbital's own bookkeeping ---------------------------------------------

def read_state(workspace: str) -> dict:
    try:
        with open(os.path.join(orbital_dir(workspace), STATE_FILENAME), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def update_state(workspace: str, **changes) -> dict:
    """Set keys (``None`` removes one). Only inside a project already using
    topics, or while it is being changed to them."""
    with lock(workspace):
        data = read_state(workspace)
        for k, v in changes.items():
            if v is None:
                data.pop(k, None)
            else:
                data[k] = v
        write_state(workspace, data)
        return data


def write_state(workspace: str, data: dict) -> None:
    os.makedirs(orbital_dir(workspace), exist_ok=True)
    memory_entries._atomic_write(
        os.path.join(orbital_dir(workspace), STATE_FILENAME),
        json.dumps(data, ensure_ascii=False, indent=1) + "\n")


def active(workspace: str | None) -> bool:
    """Does this project use topics?"""
    return bool(ENABLED and workspace and read_state(workspace).get("adopted"))


def on_write(workspace: str, name: str, content: str) -> str:
    """The text to put in file ``name`` (``page_name_for_path``) for a write by
    one of Orbital's own tools: ids and dates on its notes. A note the write
    drops goes to the topic's history first, unless it stands elsewhere."""
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    topic, _, file = name.partition("/")
    with lock(workspace):
        page = whole = read_page(workspace, topic)
        if file and not file.startswith("_"):
            page = _read_file(os.path.join(topic_dir(workspace, topic), f"{file}.md"))
        if not page.writable or not whole.writable:
            raise ReadOnly(f"{page.path} was written by a newer Orbital or is not plain text; "
                           "it can be read, not changed")
        if file.startswith("_"):
            return content                     # refresh completes the header and builds the list
        head, _fields, body = _header(content)
        body = stamp_notes(body, project_ids(workspace), today=memory_entries._today(), prev=page.body)
        left = {b.id for b in _notes_in(body)[2]}
        _rebuild(workspace, [topic])           # an agent's shell may just have copied the note
        own = (topic, os.path.basename(page.path))

        def elsewhere(eid: str) -> bool:
            return any(eid in {b.id for b in _read_file(_note_file(workspace, *k.path)).notes}
                       for k in table(workspace).live(eid) if k.path != own)
        gone = [b for b in page.notes if b.id and b.id not in left and not elsewhere(b.id)]
        if gone:
            add_history(workspace, topic, [set_labels(b.lines, {"retired": memory_entries._today()})
                                           for b in gone], title=whole.title)
        return "\n".join([*head, body]) if head else body


def after_write(workspace: str, resolved_path: str) -> None:
    """One of Orbital's own tools changed a file; keep the index current."""
    if not active(workspace):
        return
    here = os.path.realpath(resolved_path)
    if here.startswith(os.path.realpath(orbital_dir(workspace)) + os.sep) and here.endswith(".md"):
        from agent_os.agent import topic_record
        try:
            if name := page_name_for_path(resolved_path, workspace):
                topic_record.absorb(workspace, [name.partition("/")[0]])         # label lines, then the index
            else:
                refresh(workspace)
        except (OSError, Changed, ReadOnly):
            logger.warning("topic index not rebuilt after a write to %s", resolved_path, exc_info=True)


# --- after someone else wrote ----------------------------------------------

def stamp_page(workspace: str, name: str, attrib: dict | None = None) -> None:
    """Ids for the notes of a topic, or the tray, that have none."""
    def change(path: str) -> None:
        f = _read_file(path)
        ids = [b.id for b in f.notes]
        if not f.writable or (None not in ids and len(set(ids)) == len(ids)):
            return
        write_page(f, stamp_notes(f.body, taken, today=memory_entries._today()), attrib=attrib)
    with lock(workspace):
        page, taken = read_page(workspace, name), project_ids(workspace)
        for f in page.parts if page.writable else ():
            _retry(lambda: change(f.path))


def _lacks(page: Page) -> list[str]:
    have = {m.group("key") for ln in page.head if (m := _HEADER_KEY_RE.match(ln))}
    return [k for k in ("format", "title", "when") if k not in have]


def _complete_header(workspace: str, name: str) -> None:
    """What ``_topic.md`` lacks of ``format``, ``title`` and ``when``."""
    page = read_page(workspace, name)
    if not page.writable or not page.exists:
        return
    lacks = _lacks(page)
    if not page.head:
        page.head = header_lines(page.title, page.fields.get("when", ""))
    for k in lacks:
        page.head = with_header_field(page, k, {"format": str(FORMAT), "title": page.title}.get(
            k, page.fields.get("when", "")))
    if lacks:
        _replace(page.path, page.raw, page.text)


def reconcile(workspace: str) -> None:
    """``refresh`` for the whole project, after a start or when an old file was
    written: also finishes a stopped retirement, and leaves one copy of a note
    that a stopped move left in two places (the one that is a rule, a decision
    or a warning, if only one is). Never adds or removes words."""
    with lock(workspace):
        t = table(workspace)
        _rebuild(workspace, {*t.places(), *t.marks})
        _finish_retire(workspace)
        _one_history(workspace)
        refresh(workspace, sorted({*t.places(), *t.marks}))


def _one_id_each(workspace: str, places) -> list[str]:
    """Look up every id of the named topics. One that stands somewhere else
    too is settled by ``_one_copy_one_id``, with the files that hold it read
    again. Returns the topics that were written."""
    t = table(workspace)
    twice = {k.id: holders for p in places if p in t.shelves and not p.startswith(_HISTORY)
             for k in t.shelves[p].notes if k.id and len(holders := t.live(k.id)) > 1}
    taken = project_ids(workspace) if twice else set()
    for eid, holders in twice.items():
        seen: dict[str, tuple[str, Page, state_blocks.Block]] = {}
        for place, file in dict.fromkeys(k.path for k in holders):
            f = _read_file(_note_file(workspace, place, file))
            if t.shelves[place].writable and f.writable:
                f = _one_copy_one_id(workspace, place, f, seen, taken)
            for b in f.notes:
                if b.id == eid:
                    seen.setdefault(eid, (place, f, b))
    return list(dict.fromkeys(k.place for holders in twice.values() for k in holders))


def _one_copy_one_id(workspace: str, name: str, f: Page,
                     seen: dict[str, tuple[str, Page, state_blocks.Block]], taken: set[str]) -> Page:
    """File ``f`` without the notes that were ``seen`` before, and with new
    ids, not of ``taken``, where another note has the same. Of two copies the protected one
    stays; two that are protected in different ways are two notes."""
    again, clash = [], []
    for b in f.notes:
        if b.id not in seen:
            continue
        where, other_file, other = seen[b.id]
        if words(other) != words(b) or not (
                protection(b) <= protection(other) or protection(other) < protection(b) and other_file.writable):
            clash.append(b)
        elif protection(b) <= protection(other):
            again.append(b)
        else:
            _drop(workspace, where, {key(other)}, only=other_file.path)
            seen[b.id] = (name, f, b)
    if clash:
        body = f.body
        for b in clash:
            fresh = memory_entries.new_entry_id(memory_entries._entry_title(b), taken)
            taken.add(fresh)
            body = replace_note(body, b, set_labels(b.lines, {"id": fresh}))
        with contextlib.suppress(Changed):
            write_page(f, body)
    if again:
        _drop(workspace, name, {key(b) for b in again}, only=f.path)
    return _read_file(f.path) if clash or again else f
