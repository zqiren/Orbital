# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Topic pages: the project's lasting notes, one file per topic.

Files, all under ``orbital/`` of the project:

- ``topics/<name>.md``          one topic. A header (``format``, ``title``,
                                ``when``: the moment to open it) and notes.
- ``topics/_tray.md``           notes not sorted into a topic yet.
- ``topics/history/<name>.md``  notes of that topic that were replaced.
- ``INDEX.md``                  key files first, then the topic lines, which
                                Orbital builds from the page headers between
                                two markers.
- ``.topics.json``              Orbital's own bookkeeping. Losing it loses no
                                note.

A note is the entry every memory file already uses: a ``- `` bullet, one
hidden ``<!--mem …-->`` line under it, optional indented detail. The hidden
line gains labels (``LABELS`` below). Labels this version does not know are
kept byte for byte, because the hidden line is edited in place.

The pages belong to the user as much as to Orbital, so a write changes only
the lines it is about. A page with a higher ``format`` number, or one that is
not valid UTF-8, is shown and indexed but never rewritten.

Every write here compares the file with what was read just before replacing
it (``_replace``), because agents and people write these files without any
lock. A file keeps the line endings and the byte order mark it has; a new one
gets LF on every system, so a project synced between computers stays the same.
Moves write the destination first and the source second: a stop in between
leaves a duplicate, which ``reconcile`` removes by id.
"""

from __future__ import annotations

import codecs
import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field

from agent_os.agent import memory_entries, state_blocks, user_flags

logger = logging.getLogger(__name__)

# The one switch. While it is False no project is changed to topic pages and
# every reader and writer behaves as before.
ENABLED = True

FORMAT = 1
TRAY = "_tray"
GROUP_PREFIX = "_group-"
STATE_FILENAME = ".topics.json"

LABELS = (
    "kind",         # lesson | decision | fact | file | rule (the user's own words)
    "by",           # the agent that wrote it
    "source",       # where an imported note came from
    "before",       # the action this note warns about; it leads its page
    "also",         # another topic it belongs to as well (comma separated)
    "replaces",     # id(s) of the note(s) it replaced
    "replaced_by",  # on a note in history: the id that replaced it
    "disagrees",    # id(s) of notes that say something else
    "unconfirmed",  # an agent inferred it, the user did not say it
    "section",      # the heading it stood under in the old file
    "split_from",   # the id of the old note it was cut out of
)
KINDS = ("lesson", "decision", "fact", "file", "rule")

TOPICS_OPEN = "<!--topics:start (built by Orbital from the topic files)-->"
TOPICS_CLOSE = "<!--topics:end-->"
TOPICS_HEADING = "## Topics: open the file before you start"
TRAY_HEADING = "### Not sorted yet: details in `orbital/topics/_tray.md`"
HISTORY_LINE = "- Replaced notes that no topic page links to; only for searching →"
LINKS_OPEN = "<!--links:start (built by Orbital)-->"
LINKS_CLOSE = "<!--links:end-->"

_OPEN_RE = re.compile(r"^\s*<!--\s*topics:start\b")
_CLOSE_RE = re.compile(r"^\s*<!--\s*topics:end\b")
_LINKS_RE = re.compile(r"\n*^<!--links:start\b.*?^<!--links:end-->[ \t]*$", re.DOTALL | re.MULTILINE)
_LINK_ROW_RE = re.compile(r"^\* .* → `[^`]+\.md` in this folder\s*$")
_TOPIC_LINE_RE = re.compile(r"→ `orbital/topics/(?P<name>[^`/]+)\.md`\s*$")
_HEADER_KEY_RE = re.compile(r"^(?P<key>[A-Za-z_][\w-]*):[ \t]*(?P<value>.*)$")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)),
                     *(f"lpt{i}" for i in range(10))}
_TRAY_HEADLINE_TOKENS = 34
LABEL_MAX_CHARS = 160


class Changed(RuntimeError):
    """The file on disk is not the one that was read."""


class ReadOnly(RuntimeError):
    """The page may not be rewritten by this version."""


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


def page_path(workspace: str, name: str) -> str:
    return os.path.join(topics_dir(workspace), f"{name}.md")


def history_path(workspace: str, name: str) -> str:
    return os.path.join(topics_dir(workspace), "history", f"{name}.md")


def index_path(workspace: str) -> str:
    return os.path.join(orbital_dir(workspace), "INDEX.md")


def rel_page(name: str) -> str:
    return f"orbital/topics/{name}.md"


def shown_path(path: str) -> str:
    """``path`` as agents are shown it: with ``/`` throughout. On Windows that
    opens in every tool and shell agents use there, Git Bash included, which
    takes a ``\\`` for an escape. Elsewhere a ``\\`` is part of a name and stays."""
    return path.replace(os.sep, "/")


def page_name_for_path(resolved_path: str, workspace: str) -> str | None:
    """``name`` when the path is ``<ws>/orbital/topics/<name>.md``."""
    try:
        rp = os.path.realpath(resolved_path)
        if os.path.dirname(rp) != os.path.realpath(topics_dir(workspace)):
            return None
    except OSError:
        return None
    base = os.path.basename(rp)
    return base[:-3] if base.endswith(".md") else None


def valid_name(name: str) -> bool:
    return bool(_NAME_RE.match(name)) and name not in _WINDOWS_RESERVED


def new_topic_name(wanted: str, title: str, taken) -> str:
    """A fixed file name in plain letters, unique among ``taken``."""
    base = re.sub(r"[^a-z0-9]+", "-", (wanted or "").lower()).strip("-")[:36].strip("-")
    if not base or base in _WINDOWS_RESERVED:
        ascii_title = re.sub(r"[^a-z0-9]+", "-", (title or "").lower()).strip("-")[:36].strip("-")
        only_ascii = all(ord(c) < 128 for c in title or "")
        base = ascii_title if ascii_title and only_ascii and ascii_title not in _WINDOWS_RESERVED \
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
    name: str
    path: str
    raw: bytes | None              # None: the file could not be read at all
    head: list[str]                # header lines as found, fences included
    fields: dict[str, str]
    body: str                      # everything after the header
    writable: bool
    lines: list[str] = field(default_factory=list)
    notes: list[state_blocks.Block] = field(default_factory=list)

    @property
    def readable(self) -> bool:
        return self.raw is not None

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
        return memory_entries.est_tokens(self.body)

    def touched(self) -> str:
        return max((b.fields.get("touched") or b.created or "" for b in self.notes), default="")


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
    number = fields.get("format", "")
    if number and not (number.isdigit() and int(number) <= FORMAT):
        writable = False
    body, lines, notes = _notes_in(body)
    return Page(name, path, raw, head, fields, body, writable, lines, notes)


def read_page(workspace: str, name: str) -> Page:
    path = page_path(workspace, name)
    return parse_page(_read_bytes(path), name, path)


def read_history(workspace: str, name: str) -> Page:
    path = history_path(workspace, name)
    return parse_page(_read_bytes(path), name, path)


def topic_names(workspace: str) -> list[str]:
    """Every file a topic lives in, whatever the user named it. A leading
    ``_`` or ``.`` is Orbital's (tray, groups) or an editor's."""
    try:
        with os.scandir(topics_dir(workspace)) as it:
            return sorted(e.name[:-3] for e in it
                          if e.name.endswith(".md") and e.name[0] not in "_." and e.is_file())
    except OSError:
        return []


def pages(workspace: str) -> list[Page]:
    return [read_page(workspace, n) for n in topic_names(workspace)]


def find_topic(workspace: str, name: str) -> str | None:
    """The topic file an agent means by ``name``, a path or a bare name."""
    want = os.path.basename((name or "").strip().strip("`").replace("\\", "/"))
    want = want[:-3] if want.endswith(".md") else want
    if want in ("tray", TRAY):
        return TRAY
    return next((n for n in topic_names(workspace) if n.lower() == want.lower()), None)


def header_lines(title: str, when: str) -> list[str]:
    return ["---", f"format: {FORMAT}", f"title: {clean_label(title)}",
            f"when: {clean_label(when, 240)}", "---"]


def with_header_field(page: Page, key: str, value: str | None) -> list[str]:
    """The page's header with one field set; a page without one gets one."""
    head = list(page.head) or header_lines(page.title, page.when)
    at = next((i for i, ln in enumerate(head)
               if (m := _HEADER_KEY_RE.match(ln)) and m.group("key") == key), None)
    if value is None:
        if at is not None:
            del head[at]
    elif at is not None:
        head[at] = f"{key}: {clean_label(value, 240)}"
    else:
        head.insert(len(head) - 1, f"{key}: {clean_label(value, 240)}")
    return head


def insert_notes(body: str, new: list[list[str]]) -> str:
    """``body`` with ``new`` notes added. The user's rules lead a page, then
    come notes that warn, then the rest, newest first: a rule or a warning goes
    under the ones already leading. Lines already there keep their order."""
    if not new:
        return body
    body, lines, blocks = _notes_in(body)
    def rank(b) -> int:
        return 0 if b.fields.get("kind") == "rule" else 1 if b.fields.get("before") else 2
    ranked = [(rank(state_blocks.parse("\n".join(n))[1][0]), n) for n in new]
    rules, warnings, others = ([ln for r, n in ranked if r == want for ln in n] for want in range(3))
    if not blocks:                             # no note yet: after what is there
        m = _LINKS_RE.search("\n" + body)
        links = m.group(0).strip("\n") if m else ""
        top = (body.replace(links, "") if links else body).strip("\n")
        parts = [p for p in (top, "\n".join(rules + warnings + others), links) if p]
        return "\n" + "\n\n".join(parts) + "\n"
    rules_at = rest_at = blocks[0].start
    for b in blocks:
        if rank(b) == 2:
            break
        if rank(b) == 0 and rules_at == rest_at:
            rules_at = b.end + 1
        rest_at = b.end + 1
    return "\n".join([*lines[:rules_at], *rules, *lines[rules_at:rest_at], *warnings, *others, *lines[rest_at:]])


def key(b: state_blocks.Block) -> tuple[str | None, str]:
    """What a caller names a note by when it takes it away: with its words, so
    a note someone changed meanwhile is another note and stays."""
    return b.id, words(b)


def remove_notes(body: str, gone_keys: set[tuple[str | None, str]]) -> str:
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
    ``Changed`` when that note does not stand there with the same words."""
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
        for attempt in range(5):
            if _read_bytes(path) != seen:      # saved by someone meanwhile
                raise Changed(path)
            try:
                os.replace(tmp, path)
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
        if seen is None or _read_bytes(path) != seen:
            raise Changed(path)
        os.remove(path)
    _noted(path, seen, b"")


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
    if not page.writable:
        raise ReadOnly(page.path)
    head = page.head if head is None else head
    return _replace(page.path, page.raw, "\n".join([*head, body]) if head else body, attrib)


_OLD_FILES = ("DECISIONS.md", "LESSONS.md")
_OLD_ARCHIVES = ("DECISIONS_ARCHIVE.md", "LESSONS_ARCHIVE.md")
_STATUS_FILES = ("PROJECT_STATE.md", "PROJECT_STATE_ARCHIVE.md")


def project_ids(workspace: str) -> set[str]:
    """Every id used anywhere in the project's memory."""
    paths = [os.path.join(orbital_dir(workspace), f) for f in (*_OLD_FILES, *_OLD_ARCHIVES, *_STATUS_FILES)]
    for folder in (topics_dir(workspace), os.path.join(topics_dir(workspace), "history")):
        try:
            paths += [os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".md")]
        except OSError:
            continue
    out: set[str] = set()
    for p in paths:
        raw = _read_bytes(p)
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
              title: str = "", when: str = "", today: str | None = None) -> list[str]:
    """Add notes to a topic (or the tray). Creates the file when it is the
    tray or when ``title`` is given (tidy only). Returns the ids added, which
    differ from the ones given when an id is already used elsewhere on other
    words. A note already on the page is not added twice."""
    today = today or memory_entries._today()

    def change():
        page = read_page(workspace, name)
        exists = bool(page.raw)
        if not page.writable:
            raise ReadOnly(page.path)
        if not exists and name != TRAY and not title:
            raise FileNotFoundError(page.path)
        here = {b.id: words(b) for b in page.notes if b.id}
        taken = project_ids(workspace)
        fresh, ids = [], []
        for note in notes:
            b = state_blocks.parse("\n".join(note))[1][0]
            if b.id and here.get(b.id) == words(note):
                ids.append(b.id)
                continue
            if b.id in here:
                note = set_labels(note, {"id": None})
            done = stamp_notes("\n".join(note), taken, today=today).split("\n")
            fresh.append(done)
            ids.append(state_blocks.parse("\n".join(done))[1][0].id)
        head = page.head
        if not exists:
            head = header_lines(title or "Not sorted yet",
                                when or "Notes that no topic fits yet") if name != TRAY else \
                ["---", f"format: {FORMAT}", "title: Not sorted yet", "---"]
        if fresh:
            write_page(page, insert_notes(page.body, fresh), head, attrib)
        return ids

    with lock(workspace):
        return _retry(change)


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


def still_there(here: list[state_blocks.Block], keys: set[tuple[str | None, str]]) -> bool:
    """Does any of the notes ``keys`` still stand ``here``? One that has other
    words now is not taken away; a journalled change is told about it."""
    j = getattr(_tls, "journal", None)
    if j is not None:
        ids, there = {i for i, _w in keys if i}, {key(b) for b in here}
        j.edited += [b.id for b in here if b.id in ids and key(b) not in keys
                     and not any(k in there for k in keys if k[0] == b.id)]
    return any(key(b) in keys for b in here)


def drop_notes(workspace: str, name: str, notes, *, attrib: dict | None = None) -> None:
    """Take notes off a page; they must already be written elsewhere. A topic
    left with nothing on it is removed, a page with other text on it stays."""
    keys = {key(b) for b in notes}

    def change():
        page = read_page(workspace, name)
        if not page.raw or not still_there(page.notes, keys):
            return
        if not page.writable:
            raise ReadOnly(page.path)
        body = remove_notes(page.body, keys)
        if _LINKS_RE.sub("", "\n" + body).strip():
            write_page(page, body, attrib=attrib)
        else:
            _remove(page.path, page.raw, attrib)
    with lock(workspace):
        _retry(change)


def locate(workspace: str, ids) -> dict[str, tuple[str, state_blocks.Block]]:
    """``id -> (page name, note)`` for notes on topic pages and in the tray."""
    want = set(ids)
    out: dict[str, tuple[str, state_blocks.Block]] = {}
    for name in (*topic_names(workspace), TRAY):
        for b in read_page(workspace, name).notes:
            if b.id in want:
                out.setdefault(b.id, (name, b))
    return out


def retire(workspace: str, eid: str, *, replaced_by: str = "", today: str | None = None,
           attrib: dict | None = None) -> bool:
    """Move one note from its page to that topic's history."""
    today = today or memory_entries._today()
    with lock(workspace):
        found = locate(workspace, [eid]).get(eid)
        if found is None:
            return False
        name, b = found
        page = read_page(workspace, name)
        if not page.writable:
            return False
        note = set_labels(b.lines, {"retired": today, "replaced_by": replaced_by or None})
        add_history(workspace, name, [note], title=page.title, attrib=attrib)
        drop_notes(workspace, name, [b], attrib=attrib)
        return True


# --- links at the foot of a page -------------------------------------------

def _headline(b: state_blocks.Block, tokens: float = _TRAY_HEADLINE_TOKENS) -> str:
    first = b.content_lines[0][len(b.prefix):].strip() if b.content_lines else ""
    return memory_entries._cut_line(first, tokens)


def refresh_links(workspace: str, all_pages: list[Page]) -> None:
    """Under each page: one line per note that lives elsewhere and names this
    topic in ``also``, and where the topic's replaced notes are. The lines use
    ``* `` so they are never read as notes."""
    wanted: dict[str, list[str]] = {}
    tray = read_page(workspace, TRAY)
    for p in [*all_pages, tray]:
        for b in p.notes:
            for other in split_ids(b.fields.get("also")):
                if other != p.name:
                    wanted.setdefault(other, []).append(f"* {_headline(b)} → `{p.name}.md` in this folder")
    for p in all_pages:
        if not p.raw or not p.writable:
            continue
        rows = sorted(wanted.get(p.name, []))
        if os.path.isfile(history_path(workspace, p.name)):
            rows.append(f"* Replaced notes of this topic → `history/{p.name}.md` in this folder")
        text = "\n" + p.body
        # What a person wrote between the two marks moves above them.
        own = [ln for m in _LINKS_RE.finditer(text) for ln in m.group(0).split("\n")
               if ln.strip() and ln not in (LINKS_OPEN, LINKS_CLOSE, "See also:") and not _LINK_ROW_RE.match(ln)]
        bare = _LINKS_RE.sub("", text)[1:].rstrip("\n")
        if own:
            bare += "\n\n" + "\n".join(own)
        body = bare if not rows else "\n".join([bare, "", LINKS_OPEN, "See also:", *rows, LINKS_CLOSE])
        if body.rstrip("\n") != p.body.rstrip("\n"):
            try:
                write_page(p, body)
            except Changed:
                continue                       # the next refresh sees the new text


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
    key = [ln for ln in key if not _TOPIC_LINE_RE.search(ln) and ln.strip() != TOPICS_HEADING
           and not ln.startswith(HISTORY_LINE)]
    return "\n".join(key).rstrip("\n"), region


def _topic_line(page: Page) -> str:
    when = clean_label(page.when, 240).rstrip(".。;；")
    return f"- {when}. → `{rel_page(page.name)}`"


def _groups(all_pages: list[Page]) -> dict[str, list[Page]]:
    """Pages folded under one index line, by the ``group`` in their header. One
    page alone is no group."""
    out: dict[str, list[Page]] = {}
    for p in all_pages:
        g = p.fields.get("group", "")
        if g and p.readable:
            out.setdefault(g, []).append(p)
    return {g: ps for g, ps in out.items() if len(ps) > 1}


def _history_names(workspace: str) -> list[str]:
    try:
        return sorted(n[:-3] for n in os.listdir(os.path.join(topics_dir(workspace), "history"))
                      if n.endswith(".md") and n[0] != ".")
    except OSError:
        return []


def _group_name(title: str) -> str:
    return GROUP_PREFIX + new_topic_name("", title, ())


def build_region(workspace: str, all_pages: list[Page], prev: list[str]) -> list[str]:
    """The topic part of the index, markers included."""
    groups = _groups(all_pages)
    folded = {p.name for ps in groups.values() for p in ps}
    kept = {m.group("name"): ln for ln in prev if (m := _TOPIC_LINE_RE.search(ln))}
    rows: list[str] = []
    for p in all_pages:
        if p.name in folded:
            continue
        if not p.readable:                     # keep the last line we had
            rows.append(kept.get(p.name) or f"- {p.title}. → `{rel_page(p.name)}`")
        elif p.raw:
            rows.append(_topic_line(p))
    for title, ps in sorted(groups.items()):
        inside = "; ".join(clean_label(p.title, 60) for p in ps)
        rows.append(f"- {clean_label(title)}: {inside} → `{rel_page(_group_name(title))}`")
    tray = read_page(workspace, TRAY)
    if tray.notes:
        rows += ["", TRAY_HEADING]
        for b in tray.notes:
            rows.append(f"- {_headline(b)}")
    alone = [n for n in _history_names(workspace) if n not in {p.name for p in all_pages}]
    if alone:
        rows += ["", f"{HISTORY_LINE} " + ", ".join(f"`{rel_page('history/' + n)}`" for n in alone)]
    return [TOPICS_OPEN, TOPICS_HEADING, *(rows or ["- No topics yet."]), TOPICS_CLOSE]


def _write_groups(workspace: str, all_pages: list[Page]) -> None:
    groups = {_group_name(t): (t, ps) for t, ps in _groups(all_pages).items()}
    folder = topics_dir(workspace)
    try:
        present = [n for n in os.listdir(folder) if n.startswith(GROUP_PREFIX) and n.endswith(".md")]
    except OSError:
        return
    for name, (title, ps) in groups.items():
        path = page_path(workspace, name)
        text = "\n".join([f"# {title}", "", "Built by Orbital from the topic files. Open the one that matches.", "",
                          *(f"* {clean_label(p.when, 240)} → `{p.name}.md` in this folder" for p in ps)])
        _replace(path, _read_bytes(path), text)
    for n in present:
        if n[:-3] not in groups:
            path = os.path.join(folder, n)
            _remove(path, _read_bytes(path))


def refresh_index(workspace: str) -> bool:
    """Rebuild the topic part of INDEX.md, the group lists and the links under
    pages. A line a person put between the markers moves to the part above."""
    with lock(workspace):
        refresh_links(workspace, pages(workspace))

        def change():
            all_pages = pages(workspace)
            _write_groups(workspace, all_pages)
            path = index_path(workspace)
            raw = _read_bytes(path)
            if raw is None:
                return False
            page = parse_page(raw, "INDEX", path)
            if raw and not page.writable:
                logger.warning("%s is not valid text; the topic lines were not rebuilt", path)
                return False
            # The old header line says decisions and lessons have files of their own.
            key, prev = split_index(memory_entries.strip_format_header(page.text))
            state = read_state(workspace)
            region = build_region(workspace, all_pages, prev)
            ours = set(state.get("region") or [])
            if ours:
                foreign = [ln for ln in prev if ln.strip() and ln not in region
                           and not any(o.startswith(ln) for o in ours)      # ours, or ours cut short
                           and not _TOPIC_LINE_RE.search(ln) and not ln.startswith(("[...", HISTORY_LINE))]
                if foreign:
                    key = key + "\n" + "\n".join(foreign)
            if not key.strip():
                key = "# INDEX"
            done = _replace(path, raw, key.rstrip("\n") + "\n\n" + "\n".join(region))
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
    topic pages, or while it is being changed to them."""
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
    """Does this project use topic pages?"""
    return bool(ENABLED and workspace and read_state(workspace).get("adopted"))


def on_write(workspace: str, name: str, content: str) -> str:
    """The text to put on page ``name`` for a write by one of Orbital's own
    tools: ids and dates on its notes. A note the write drops goes to the
    topic's history first, unless it stands on another page."""
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    with lock(workspace):
        page = read_page(workspace, name)
        if not page.writable:
            raise ReadOnly(f"{page.path} was written by a newer Orbital or is not plain text; "
                           "it can be read, not changed")
        head, _fields, body = _header(content)
        body = stamp_notes(body, project_ids(workspace), today=memory_entries._today(), prev=page.body)
        left = {b.id for b in _notes_in(body)[2]}
        gone = [b for b in page.notes if b.id and b.id not in left]
        elsewhere = {i for i, (n, _b) in locate(workspace, [b.id for b in gone]).items() if n != name}
        gone = [b for b in gone if b.id not in elsewhere]
        if gone:
            add_history(workspace, name, [set_labels(b.lines, {"retired": memory_entries._today()})
                                          for b in gone], title=page.title)
        return "\n".join([*head, body]) if head else body


def after_write(workspace: str, resolved_path: str) -> None:
    """One of Orbital's own tools changed a file; keep the index current."""
    if not active(workspace):
        return
    here = os.path.realpath(resolved_path)
    if here.startswith(os.path.realpath(orbital_dir(workspace)) + os.sep) and here.endswith(".md"):
        from agent_os.agent import topic_record
        try:
            if page_name_for_path(resolved_path, workspace):
                topic_record.absorb(workspace)         # label lines, then the index
            else:
                reconcile(workspace)
        except (OSError, Changed, ReadOnly):
            logger.warning("topic index not rebuilt after a write to %s", resolved_path, exc_info=True)


# --- after someone else wrote ----------------------------------------------

def stamp_page(workspace: str, name: str, attrib: dict | None = None) -> None:
    def change():
        page = read_page(workspace, name)
        if not page.raw or not page.writable:
            return
        ids = [b.id for b in page.notes]
        if None not in ids and len(set(ids)) == len(ids):
            return
        body = stamp_notes(page.body, project_ids(workspace), today=memory_entries._today())
        write_page(page, body, attrib=attrib)
    with lock(workspace):
        _retry(change)


def reconcile(workspace: str) -> None:
    """Bring the files in order after writes Orbital did not make: ids for new
    notes, one copy of a note that a stopped move left in two places, one id
    per note, and the index. Never adds or removes words."""
    with lock(workspace):
        seen: dict[str, tuple[str, str]] = {}
        for name in (*topic_names(workspace), TRAY):
            stamp_page(workspace, name)
            page = read_page(workspace, name)
            if not page.writable:
                for b in page.notes:
                    seen.setdefault(b.id or "", (name, words(b)))
                continue
            again = [b for b in page.notes if b.id in seen and seen[b.id][1] == words(b)]
            clash = [b for b in page.notes if b.id in seen and seen[b.id][1] != words(b)]
            if clash:
                taken = project_ids(workspace)
                body = page.body
                for b in clash:
                    fresh = memory_entries.new_entry_id(memory_entries._entry_title(b), taken)
                    taken.add(fresh)
                    body = replace_note(body, b, set_labels(b.lines, {"id": fresh}))
                try:
                    write_page(page, body)
                except Changed:
                    pass
            if again:
                drop_notes(workspace, name, again)
            for b in read_page(workspace, name).notes:
                seen.setdefault(b.id or "", (name, words(b)))
        refresh_index(workspace)
