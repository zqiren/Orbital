# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The files a native session's *commands* made (2026-12-03).

A session imported from another agent's history is recorded writing a file
only by its write tools (``HistorySession.edits`` / ``creates``). A file its
shell made (``node chart.cjs > out.json``, a heredoc, a build script writing
a PDF) has no recorded author, so the project page could not draw it. This
module finds those, once, when the history scanner reads the session
(``history.HistoryScanner.collect``, cached with the session like its
edits), never on a page load.

The rule is the Orbit plugin's (``src/orbital_plugin/core/artifacts.py``
``made_by_commands`` and its helpers; same owner, GPL-3.0-or-later), ported.
A session made a file when all of these hold:

* **Under its folder**: the file is under the folder the session ran in
  (``roots``: never a container folder such as home, Desktop, Documents, a
  temporary or an agent's private one). The walk does not follow links and
  leaves out hidden folders and files, the agents' own folders, the
  dependency and build folders the project page never draws
  (``context_page.artifacts.SKIP_FOLDERS``), a virtual environment, another
  repository inside the folder, a folder that stages a home of its own (a
  test's fixtures: ``_stages_a_home``), a top-level ``uploads/`` (the
  person's own uploads), the instruction files and the formats the page
  never draws (``context_page.artifacts.NOT_DRAWN``: media, fonts, binaries,
  logs); and it stops after ``WALK_MAX`` files per folder.
* **Born while it ran**: the file's birth time is inside the session's
  first and last record (``SLACK_BEFORE`` before, ``SLACK_AFTER`` after).
  Where the system keeps no birth time the modified time stands in.
* **Named by it**: the file's name is in the session's own files (its
  transcript and, for Claude Code, its sub-agents'), as a whole name
  (``BP.pdf`` is not found inside ``Orbital-BP.pdf``). A document or a
  video by its name alone; anything else (pages, code, data, text) by its
  folder and name (``work/out.json``), with as many folders before them as
  it takes to name no other file of the same name there, up to the whole
  path (``index.html`` or ``data.json`` alone names a file in every other
  folder too).
* **Not a copy, not its own write tool's**: a file other than a document
  that is byte for byte an older file of the same name in the folder (a
  build copying ``public/``, a fixture copied in), or an HTML page whose
  scripts only run on a server (an app's entry page), is not made; a file
  the session's own write tools wrote is theirs (each file once).

**Differences from the plugin's rule**, on purpose:

* Any format counts (the plugin looks only for documents and pages): the
  project page draws whatever an agent wrote. So everything that is not a
  document or a video is named by its folder and name, as the plugin names
  pages, and gets its copy check.
* **Born** inside the window, not born *or modified*: a file a later command
  rewrote in place keeps its creator, and the walk can skip every folder
  whose own modified time is before the window (a file born there would
  have moved it), so a folder's files are stat'ed only when it changed
  during the session. A file a command only rewrote is not credited to it.
* Only the folder the session ran in: the history has no project yet (the
  plugin also looks in the project folder it placed the session in).

Who else could claim it (two sessions naming the same newborn file, another
session's write tool) is settled where the claims meet, on the project page
(``context_page.page``): never here, where one session is read alone.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import unicodedata
from datetime import datetime, timezone

# The rule the stored answers were found by: bump when it changes, and every
# cached session has its commands' files found again (not its words re-read).
# 2: the formats the page never draws (media, fonts, binaries, logs:
#    ``context_page.artifacts.NOT_DRAWN``) are not candidates.
MADE_RULE = "2"

# "Born while the session ran": a script may start writing just before the
# record that ran it, and finish after the session's last record.
SLACK_BEFORE = 5.0
SLACK_AFTER = 60.0
WALK_MAX = 50_000
SKIP_TOP = frozenset({"uploads"})
# Where an agent keeps its sessions: a folder holding one is a home of its own.
SESSION_STORES = (os.path.join(".claude", "projects"), os.path.join(".codex", "sessions"))
CHUNK = 1 << 22
# The history scanner's background pass (``of_session(paced=True)``) shares
# the interpreter lock with the daemon's event loop, and the matcher holds it
# through each piece (splitting a 4 MiB piece into words is tens of ms): it
# reads pieces of PACE_CHUNK and sleeps PACE_PAUSE after each, so a request
# waits behind at most one small piece. Measured 2026-12-03 on an isolated
# daemon, GET /api/v2/settings while the pass ran: 4 MiB unpaced, median
# 124 ms / worst 234 ms (idle: 5 / 20 ms); 512 KiB + 2 ms, median 6 ms, p99
# 29-100 ms, the pass about a third slower.
PACE_CHUNK = 1 << 19
PACE_PAUSE = 0.002
_sleep = time.sleep
# A file read whole to tell a copy or an app's page (the plugin's cap).
READ_CAP = 1 << 20
# The most files one session is credited with (the readers' own cap on a
# session's edits, ``sources._common._MAX_PATHS``).
MAX_MADE = 400


def _rule_sets():
    """``(instruction files, own folders, skipped folders, named by name
    alone, no copy check, formats never drawn)``: the project page's lists
    (``context_page/artifacts.py``), so what is walked here is what the page
    could draw."""
    from agent_os.context_page import artifacts as art
    return (art.INSTRUCTION_FILES, art.OWN_FOLDERS, art.SKIP_FOLDERS,
            art.DOCUMENTS + art.VIDEOS, art.DOCUMENTS, art.NOT_DRAWN)


_birth_known: bool | None = None


def birth_known() -> bool:
    """Whether this system keeps a file's birth time (macOS, Windows)."""
    global _birth_known
    if _birth_known is None:
        try:
            st = os.stat(os.path.dirname(os.path.abspath(__file__)))
            _birth_known = getattr(st, "st_birthtime", None) is not None or os.name == "nt"
        except OSError:
            _birth_known = False
    return _birth_known


def _born(st) -> float:
    b = getattr(st, "st_birthtime", None)
    if b is None and os.name == "nt":
        b = st.st_ctime                 # creation time on Windows before 3.12
    return b if b is not None else st.st_mtime


def roots_of(cwd: str | None, env) -> tuple[str, ...]:
    """Where a session's commands are looked for: the folder it ran in,
    never a container, temporary or private folder."""
    if not cwd or not os.path.isabs(cwd):
        return ()
    f = os.path.normpath(cwd)
    if env is not None and (env.is_container(f) or env.is_temp(f) or env.is_private(f)):
        return ()
    return (f,)


# --------------------------------------------------------------------------
# The folder, walked once per scan pass
# --------------------------------------------------------------------------


class _Tree:
    __slots__ = ("dirs", "by_name", "born")

    def __init__(self):
        self.dirs: list[tuple[str, float, list[str]]] = []   # (folder, its mtime, its files' paths)
        self.by_name: dict[str, list[str]] = {}
        self.born: dict[str, float | None] = {}               # path -> birth time (None: gone)


class Disk:
    """Each folder walked once per ``Disk`` (one scan pass): its folders and
    their file names, each file stat'ed only when asked about (once)."""

    def __init__(self):
        self._trees: dict[str, _Tree] = {}
        self._lock = threading.Lock()

    def tree(self, root: str) -> _Tree:
        with self._lock:
            t = self._trees.get(root)
            if t is None:
                t = self._trees[root] = _walk(root)
            return t

    @staticmethod
    def born(tree: _Tree, path: str) -> float | None:
        if path not in tree.born:
            try:
                tree.born[path] = _born(os.stat(path, follow_symlinks=False))
            except OSError:
                tree.born[path] = None
        return tree.born[path]


def _stages_a_home(entries) -> bool:
    """Whether one of these folders is a home of its own (an agent keeps its
    sessions there): the folder holding it is a machine staged for a run, a
    test's fixtures or a demo's rig."""
    for e in entries:
        try:
            if e.name.startswith(".") or not e.is_dir(follow_symlinks=False):
                continue
        except OSError:
            continue
        if any(os.path.isdir(os.path.join(e.path, s)) for s in SESSION_STORES):
            return True
    return False


def _walk(root: str) -> _Tree:
    files_rule, own, skip, _by_name, _exempt, not_drawn = _rule_sets()
    tree = _Tree()
    seen = 0
    stack = [root]
    while stack:
        folder = stack.pop()
        try:
            mtime = os.stat(folder, follow_symlinks=False).st_mtime
            with os.scandir(folder) as it:
                entries = list(it)
        except OSError:
            continue
        if folder != root and any(e.name in ("pyvenv.cfg", ".git") for e in entries):
            continue                    # a virtual environment, another repository
        if folder != root and _stages_a_home(entries):
            continue
        names: list[str] = []
        dirs: list[str] = []
        for e in entries:
            name = e.name
            if name.startswith("."):
                continue
            try:
                if e.is_symlink():
                    continue
                if e.is_dir(follow_symlinks=False):
                    if name.lower() in own or name in skip or (folder == root and name in SKIP_TOP):
                        continue
                    dirs.append(e.path)
                    continue
                if not e.is_file(follow_symlinks=False):
                    continue
            except OSError:
                continue
            # Never drawn, so never a candidate: a film's frames would only
            # fill the session's MAX_MADE. (A file of the same name is of the
            # same format, so naming the others is unchanged.)
            if name.lower() in files_rule or name.lower().endswith(not_drawn):
                continue
            seen += 1
            if seen > WALK_MAX:
                if names:
                    tree.dirs.append((folder, mtime, names))
                return tree
            names.append(e.path)
            tree.by_name.setdefault(name, []).append(e.path)
        if names:
            tree.dirs.append((folder, mtime, names))
        stack.extend(sorted(dirs, reverse=True))
    return tree


# --------------------------------------------------------------------------
# Is the file named in the session's files
# --------------------------------------------------------------------------


def _forms(needle: str) -> list[bytes]:
    """The ways a name can be written in a session's files: as is (both
    Unicode forms), JSON-escaped (``\\u…``, a quote), a space escaped for
    the shell; a folder's ``/`` also as ``\\`` (Windows)."""
    out: list[bytes] = []
    variants = {needle}
    if "/" in needle:
        variants.add(needle.replace("/", "\\"))
    for v in list(variants):
        variants |= {unicodedata.normalize("NFC", v), unicodedata.normalize("NFD", v)}
    for n in sorted(variants):
        for f in (n, json.dumps(n)[1:-1], json.dumps(n, ensure_ascii=False)[1:-1]):
            for g in (f, f.replace(" ", "\\\\ ") if " " in f else f):
                b = g.encode("utf-8")
                if b not in out:
                    out.append(b)
    return out


_NAME_BYTES = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.")
_ALNUM = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def _bounded(buf: bytes, i: int, j: int, wide: bool) -> bool:
    """Whether ``buf[i:j]`` is a whole name: nothing of a longer name right
    before it (a JSON escape such as ``\\n`` is not) or right after it. A
    name starting with a non-Latin character (``wide``) must not follow one."""
    if i > 0:
        c = buf[i - 1]
        if c in _NAME_BYTES and not (i >= 2 and buf[i - 2] == 0x5C and c in b"ntr"):
            return False
        if wide and c >= 0x80:
            return False
    if j < len(buf):
        c = buf[j]
        if c in _ALNUM or c in b"_-":
            return False
        if c == 0x2E and j + 1 < len(buf) and buf[j + 1] in _ALNUM:
            return False
    return True


# A name's own bytes, kept by the pre-filter; every other byte splits words.
_WORD_BYTES = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.")
_SPLIT = bytes(b if b in _WORD_BYTES else 0x20 for b in range(256))
# A word with a dot inside that a name may end at (``out.json..next``,
# ``out.json._x``: the dot is not followed by a letter or digit).
_INNER_END = re.compile(rb"\.(?<=[A-Za-z0-9]\.)(?=[._\-])")
# Up to this many last parts to look for, each is looked for in a piece as
# it is (finding it inside a longer word too: a superset); more, and the
# piece is split into words once.
_FEW_WORDS = 48


def _words(buf: bytes) -> set[bytes]:
    """``buf``'s words (``_SPLIT``), and each word cut where a name may end
    inside it."""
    split = buf.translate(_SPLIT)
    words = set(split.split())
    for m in _INNER_END.finditer(split):
        i = m.start()
        start = split.rfind(b" ", 0, i) + 1
        if i > start:
            words.add(split[start:i])
    return words


def _word_keys(name: str) -> tuple[bytes, set[bytes]] | None:
    """The words a bounded mention of ``name`` leaves once every byte that is
    not a name byte is a space (``_SPLIT``), from its last part (``242ms.png``
    of ``cap-t+242ms.png``): that part, after a JSON escape's letter when it
    is the whole name (``\\nout.json``), before an ending's dots
    (``out.json.``). None for a name with non-Latin text, a quote or a
    backslash (written escaped), or ending in a byte that is not a name
    byte: always looked for."""
    b = name.encode("utf-8")
    if not b or any(c >= 0x80 or c < 0x20 or c in b'"\\' for c in b):
        return None
    seg = b.translate(_SPLIT).split(b" ")[-1]
    if not seg:
        return None
    pres = (b"", b"n", b"t", b"r") if seg == b else (b"",)
    return seg, {pre + seg + dots for pre in pres for dots in (b"", b".", b"..", b"...")}


def _hit(buf: bytes, pairs, *, first: bool, last: bool) -> bool:
    """Whether one of the needle's forms is in ``buf`` as a whole name (the
    plugin's ``_found_in``), looked for only where its last part, the file's
    name in the same form (``pairs``: ``[(name form, [needle forms ending
    with it])]``), is."""
    for probe, forms in pairs:
        i = buf.find(probe)
        while i >= 0:
            j = i + len(probe)
            for f in forms:
                s = j - len(f)
                # judged only with its context in this piece; the overlap carries it on
                if s >= 0 and buf.startswith(f, s) and (first or s >= 2) \
                        and (last or j + 2 <= len(buf)) and _bounded(buf, s, j, f[0] >= 0x80):
                    return True
            i = buf.find(probe, i + 1)
    return False


def _left_ok(buf: bytes, i: int) -> bool:
    """``_bounded``'s left half, for a name of Latin bytes."""
    if i <= 0:
        return True
    c = buf[i - 1]
    return c not in _NAME_BYTES or (i >= 2 and buf[i - 2] == 0x5C and c in b"ntr")


def _right_ok(buf: bytes, j: int) -> bool:
    """``_bounded``'s right half."""
    if j >= len(buf):
        return True
    c = buf[j]
    if c in _ALNUM or c in b"_-":
        return False
    return not (c == 0x2E and j + 1 < len(buf) and buf[j + 1] in _ALNUM)


# The bytes of a name written as is in every form (``_forms``): printable
# Latin, no space, quote, backslash or folder separator.
_PLAIN = frozenset(range(0x21, 0x7F)) - frozenset(b'/\\"')


def _plain(needle: str) -> bytes | None:
    """The needle as bytes when its parts are ``_PLAIN`` bytes, between
    ``/`` (the quick path), else None."""
    b = needle.encode("utf-8")
    parts = b.split(b"/")
    if any(not p or any(c not in _PLAIN for c in p) for p in parts):
        return None
    return b


def _seps(buf: bytes, p: int) -> list[tuple[bytes, int]]:
    """The folder separators that may end right before ``p``: ``/``, ``\\``
    and, JSON-escaped, ``\\\\``, with where each begins."""
    out = []
    if p >= 1 and buf[p - 1] == 0x2F:
        out.append((b"/", p - 1))
    elif p >= 1 and buf[p - 1] == 0x5C:
        out.append((b"\\", p - 1))
        if p >= 2 and buf[p - 2] == 0x5C:
            out.append((b"\\\\", p - 2))
    return out


def _quick(buf: bytes, base: bytes, table: dict, depth: int, *, first: bool, last: bool) -> set[bytes]:
    """The needles of ``table`` (``{b"folder/name": …}``, all ending with
    ``base``) in ``buf`` as whole names, separated by ``/`` or by
    backslashes (the same ones throughout): read backwards from each place
    the name is, folder by folder."""
    hits: set[bytes] = set()
    i = buf.find(base)
    while i >= 0 and len(hits) < len(table):
        j = i + len(base)
        if (last or j + 2 <= len(buf)) and _right_ok(buf, j):
            if base in table and (first or i >= 2) and _left_ok(buf, i):
                hits.add(base)
            for sep, q0 in _seps(buf, i) if depth > 1 else ():
                comps = [base]
                p, q = i, q0
                while len(comps) < depth:
                    r = q
                    while r > 0 and buf[r - 1] in _PLAIN:
                        r -= 1
                    if r == q:
                        break
                    comp = buf[r:q]
                    tries = [(r, comp)]
                    # the folder may start inside (``x+src/a.py``: after a byte
                    # that is not a name byte), or after a JSON escape's letter
                    # (``\\nsrc/a.py``)
                    tries += [(r + k, comp[k:]) for k in range(1, len(comp)) if comp[k - 1] not in _NAME_BYTES]
                    if len(comp) > 1 and comp[:1] in (b"n", b"t", b"r") and r >= 1 and buf[r - 1] == 0x5C:
                        tries.append((r + 1, comp[1:]))
                    for start, c in tries:
                        cand = b"/".join([c] + comps)
                        if cand in table and (first or start >= 2) and _left_ok(buf, start):
                            hits.add(cand)
                    comps.insert(0, comp)
                    nxt = [s for s in _seps(buf, r) if s[0] == sep]
                    if not nxt:
                        break
                    p, q = r, nxt[0][1]
        i = buf.find(base, i + 1)
    return hits


def named(needles: dict[str, str], chunks) -> set[str]:
    """The keys of ``needles`` (``{key: needle}``, a needle being a name or
    ``folder/name``) one of whose forms (``_forms``) is in the text
    ``chunks`` gives (an iterable of bytes), as a whole name: the plugin's
    ``named``, the same answer.

    Faster than the plugin's (2026-12-03: one form at a time over every
    piece took 190 s on one long session with 3,000 newborn files): each
    piece is split into words once (``_words``), and only the names among
    them are looked for, each where its last part is; a needle of Latin
    bytes is then read backwards from there (``_quick``), any other with its
    forms (``_hit``)."""
    quick: dict[bytes, dict[bytes, list[str]]] = {}     # name -> needle -> keys
    depth: dict[bytes, int] = {}
    quick_always: set[bytes] = set()
    entries: dict[str, list] = {}                       # the other needles
    by_word: dict[bytes, bytes] = {}                    # word -> its last part
    by_seg: dict[bytes, set] = {}                       # last part -> names (quick) / keys
    always: set[str] = set()

    def index(words, owner) -> None:
        seg, ws = words
        by_seg.setdefault(seg, set()).add(owner)
        for w in ws:
            by_word[w] = seg

    keep = 8
    for k, needle in needles.items():
        if not needle:
            continue
        forms = _forms(needle)
        keep = max(keep, max(len(f) for f in forms) + 8)
        name = needle.rsplit("/", 1)[-1]
        plain = _plain(needle)
        if plain is not None:
            base = name.encode("utf-8")
            quick.setdefault(base, {}).setdefault(plain, []).append(k)
            depth[base] = max(depth.get(base, 1), plain.count(b"/") + 1)
            words = _word_keys(name)
            if words is None:
                quick_always.add(base)
            else:
                index(words, ("q", base))
            continue
        probes = _forms(name)
        entries[k] = [(p, fs) for p, fs in ((p, [f for f in forms if f.endswith(p)]) for p in probes) if fs]
        words = _word_keys(name)
        if words is None:
            always.add(k)
        else:
            index(words, ("k", k))
    left = {k for t in quick.values() for ks in t.values() for k in ks} | set(entries)
    found: set[str] = set()
    tail = b""
    first = True
    it = iter(chunks)
    nxt = next(it, None)
    while nxt is not None and left:
        cur, nxt = nxt, next(it, None)
        last = nxt is None
        buf = tail + cur
        here = always & left
        bases: set[bytes] = set(quick_always)
        if by_seg:
            if len(by_seg) <= _FEW_WORDS:
                segs = {seg for seg in by_seg if seg in buf}
            else:
                segs = {by_word[w] for w in _words(buf).intersection(by_word)}
            for seg in segs:
                for kind, v in by_seg[seg]:
                    (bases.add if kind == "q" else here.add)(v)
        for base in bases:
            table = {n: ks for n, ks in quick[base].items() if any(k in left for k in ks)}
            if not table:
                continue
            for n in _quick(buf, base, table, depth[base], first=first, last=last):
                for k in table[n]:
                    found.add(k)
                    left.discard(k)
        for k in here:
            if k in left and _hit(buf, entries[k], first=first, last=last):
                found.add(k)
                left.discard(k)
        tail = buf[-keep:]
        first = False
    return found


def _needle(path: str, tree: _Tree) -> str:
    """What the session must name: a document's or a video's name; anything
    else by its folder and name, with as many folders before them as it
    takes to name no other file of the same name there, up to the whole
    path."""
    by_name = _rule_sets()[3]
    name = os.path.basename(path)
    if name.lower().endswith(by_name):
        return name
    parts = path.split(os.sep)
    others = [o.split(os.sep) for o in tree.by_name.get(name, []) if o != path]
    for k in range(2, len(parts)):
        tail = parts[-k:]
        if not any(o[-k:] == tail for o in others):
            return "/".join(tail)
    return path.replace(os.sep, "/")


# --------------------------------------------------------------------------
# Not made: a copy of an older file, an app's page
# --------------------------------------------------------------------------

_SCRIPT = re.compile(r"<script\b([^>]*)>", re.I)
_SRC = re.compile(r"""\bsrc\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""", re.I)
_DEV = (".ts", ".tsx", ".jsx", ".vue", ".svelte")


def page_needs_server(html: str) -> bool:
    """Whether a page's script cannot run from its file: a module the browser
    cannot run from a file, or a script at a server's root (a built app's
    ``/assets/…``)."""
    for m in _SCRIPT.finditer(html):
        s = _SRC.search(m.group(1))
        if not s:
            continue
        src = next(g for g in s.groups() if g is not None).strip()
        bare = src.split("?", 1)[0].split("#", 1)[0].lower()
        if bare.endswith(_DEV) or bare.startswith("/@") or "/@vite/" in bare:
            return True
        if bare.startswith("/") and not bare.startswith("//"):
            return True
    return False


def _read(path: str) -> bytes | None:
    try:
        with open(path, "rb") as fh:
            return fh.read(READ_CAP)
    except OSError:
        return None


def _not_made(path: str, born: float, tree: _Tree) -> bool:
    """A file (not a document) a command wrote that was not made: an app's
    page, or a copy of an older file of the same name in the folder."""
    data = _read(path)
    if data is None:
        return True
    if path.lower().endswith((".html", ".htm")) and page_needs_server(data.decode("utf-8", "replace")):
        return True
    try:
        size = os.path.getsize(path)
    except OSError:
        return True
    for other in tree.by_name.get(os.path.basename(path), []):
        if other == path:
            continue
        o_born = Disk.born(tree, other)
        if o_born is None or o_born >= born:
            continue
        try:
            if os.path.getsize(other) == size and _read(other) == data:
                return True
        except OSError:
            continue
    return False


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------


def _ts(iso: str | None) -> float | None:
    if not isinstance(iso, str) or not iso:
        return None
    try:
        d = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.timestamp()


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).isoformat()


def made_by_commands(*, roots, start: str | None, end: str | None, written,
                     chunks, disk: Disk) -> dict[str, str]:
    """``{path: birth ISO}``: the files a session's commands made (module
    docstring): under ``roots``, born between ``start`` and ``end`` (ISO),
    not in ``written`` (its write tools' files), named in what ``chunks()``
    gives (the session's files as bytes; None: this agent cannot say, and
    nothing is found)."""
    lo, hi = _ts(start), _ts(end)
    if not roots or lo is None or hi is None:
        return {}
    lo, hi = lo - SLACK_BEFORE, hi + SLACK_AFTER
    written = {os.path.normpath(p) for p in (written or ()) if isinstance(p, str)}
    prune = birth_known()
    cands: dict[str, tuple[float, _Tree]] = {}
    for root in roots:
        tree = disk.tree(root)
        for folder, mtime, names in tree.dirs:
            # A file born in the window moved its folder's time to then or later.
            if prune and mtime < lo:
                continue
            for path in names:
                if path in written or path in cands:
                    continue
                born = Disk.born(tree, path)
                if born is not None and lo <= born <= hi:
                    cands[path] = (born, tree)
    if not cands:
        return {}
    got = chunks()
    if got is None:
        return {}
    exempt = _rule_sets()[4]
    hits = named({p: _needle(p, t) for p, (_b, t) in cands.items()}, got)
    out: dict[str, str] = {}
    for p in sorted(hits):
        born, tree = cands[p]
        if not p.lower().endswith(exempt) and _not_made(p, born, tree):
            continue
        out[p] = _iso(born)
        if len(out) >= MAX_MADE:
            break
    return out


# --------------------------------------------------------------------------
# The session's own files, as bytes
# --------------------------------------------------------------------------


def file_chunks(paths: list[str], *, chunk: int = CHUNK, pause: float = 0.0):
    """The bytes of each file in turn, in pieces of ``chunk``; a compressed
    one (``.zst``, Codex's older rollouts) decompressed. A file that cannot
    be read is skipped. With ``pause``, sleeps that long before reading each
    next piece (the caller's work on the last one is done by then): the
    interpreter lock is free meanwhile."""
    for path in paths:
        try:
            if path.endswith(".zst"):
                import zstandard
                with open(path, "rb") as raw, \
                        zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True) as fh:
                    while piece := fh.read(chunk):
                        yield piece
                        if pause:
                            _sleep(pause)
            else:
                with open(path, "rb") as fh:
                    while piece := fh.read(chunk):
                        yield piece
                        if pause:
                            _sleep(pause)
        except Exception:
            continue
        yield b"\n"


def _claude_subagents(path: str) -> list[str]:
    """The sub-agent transcripts beside a Claude Code session file
    (``<session>/subagents/*.jsonl``)."""
    if not path.endswith(".jsonl"):
        return []
    folder = os.path.join(path[:-len(".jsonl")], "subagents")
    try:
        return sorted(e.path for e in os.scandir(folder) if e.name.endswith(".jsonl") and e.is_file())
    except OSError:
        return []


def transcript_files(agent: str, path: str) -> list[str] | None:
    """The session's own files the names are looked for in: Claude Code's
    transcript and its sub-agents', Codex's rollout. None for an agent whose
    files are not read so (it has only its write tools' files)."""
    if agent == "claude-code":
        return [path, *_claude_subagents(path)]
    if agent == "codex":
        return [path]
    return None


def of_session(s, env, disk: Disk, *, paced: bool = False) -> dict[str, str]:
    """The files one scanned session's commands made (``made_by_commands``).
    ``paced``: read in small pieces with a pause after each (``PACE_CHUNK``,
    ``PACE_PAUSE``), for a pass running beside the daemon's event loop; the
    same answer, slower."""
    files = transcript_files(s.agent, s.path)
    if files is None:
        return {}
    if paced:
        chunks = lambda: file_chunks(files, chunk=PACE_CHUNK, pause=PACE_PAUSE)     # noqa: E731
    else:
        chunks = lambda: file_chunks(files)     # noqa: E731
    return made_by_commands(
        roots=roots_of(s.cwd, env), start=s.started_at, end=s.ended_at,
        written=list(s.edits or {}) + list(s.creates or {}),
        chunks=chunks, disk=disk)


__all__ = ["MADE_RULE", "Disk", "made_by_commands", "of_session", "named", "file_chunks",
           "transcript_files", "roots_of", "page_needs_server", "birth_known"]
