# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Changing an existing project to topics, once.

``adopt`` runs at a project's first use: a full copy that nothing ever cleans
up, ids for every old note, the new layout. No model. From then on the notes
in DECISIONS / LESSONS and their archives are ``pending``; ``topic_tidy``
moves them in small batches, and until a file is empty agents are shown it as
before. Each note is written to its topic first and taken out of the old file
second, so a stop at any point leaves at most a second copy with the same id,
which ``settle`` takes away.

A chat that was already open, or an older Orbital, may still write the old
files: ``settle`` moves anything new there to the tray. It runs at the first use
after a start and when one of those files was written by someone else.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import date, datetime

from agent_os.agent import memory_entries, state_blocks, topics

logger = logging.getLogger(__name__)

LIVE = topics._OLD_FILES
ARCHIVES = topics._OLD_ARCHIVES
#: Old notes whose topic nobody could name: replaced ones only, so they are
#: for searching, never shown.
UNSORTED_HISTORY = "_unsorted"
BACKUP_PREFIX = "before-topics-"          # not a prefix the pruning knows
MOVED_LINE = "The notes of this file are in `orbital/topics/` now; `orbital/INDEX.md` says where to look."


class MoveFailed(RuntimeError):
    """The project stays as it was and is tried again later."""


# --- reading the old files --------------------------------------------------

def _path(workspace: str, filename: str) -> str:
    return os.path.join(topics.orbital_dir(workspace), filename)


def _page(workspace: str, filename: str) -> topics.Page:
    path = _path(workspace, filename)
    return topics.parse_page(topics._read_bytes(path), filename, path)


def _entries(page: topics.Page) -> list[state_blocks.Block]:
    """The notes of an old file; the rows of an archive's contents table look
    like notes and are not."""
    a = next((i for i, ln in enumerate(page.lines) if ln.strip() == memory_entries.CONTENTS_OPEN), None)
    z = next((i for i, ln in enumerate(page.lines) if ln.strip() == memory_entries.CONTENTS_CLOSE), None)
    if a is None or z is None or z < a:
        return page.notes
    return [b for b in page.notes if not a < b.start < z]


def old_notes(workspace: str, filename: str) -> list[state_blocks.Block]:
    """The notes still in one of the old files or their archives."""
    return _entries(_page(workspace, filename))


def context_of(page: topics.Page) -> dict[int, dict[str, str]]:
    """For each note (by its first line's number): the headings it stands
    under, and for an archive when it left and what replaced it."""
    starts = {b.start for b in _entries(page)}
    inside = {i for b in page.notes for i in range(b.start + 1, b.end + 1)}
    title = next((i for i, ln in enumerate(page.lines) if state_blocks.heading_level(ln) == 1), None)
    heads: list[tuple[int, str]] = []
    gone: dict[str, str] = {}
    out: dict[int, dict[str, str]] = {}
    for i, ln in enumerate(page.lines):
        m = memory_entries._SECTION_RE.match(ln)
        if m:
            heads, gone = [], {"retired": m.group("date")}
            if m.group("into") and m.group("kind") in ("replaced", "merged"):
                gone["replaced_by"] = m.group("into")
            continue
        level = 0 if i in inside else state_blocks.heading_level(ln)
        if level and i != title:
            heads = [h for h in heads if h[0] < level] + [(level, state_blocks.heading_text(ln))]
        if i in starts:
            out[i] = {**({"section": " / ".join(t for _l, t in heads)} if heads else {}), **gone}
    return out


# --- every line of an old file is a note or a heading ------------------------

def canonical(text: str, taken: set[str], *, day: str, sections=()) -> str:
    """An old file with every piece of text in a note that has an id. Notes,
    headings and generated parts stay where they are; loose paragraphs become
    notes, and an indented line cut off from its note by a blank one goes back
    to it. ``day``: the date for notes that name none. ``sections``: headings
    that had something under them before (``section_names``)."""
    text = memory_entries.reattach_hidden_lines(text) or ""
    lines, blocks = state_blocks.parse(text)
    by_start = {b.start: b for b in blocks}
    out: list[str] = []
    last_note: int | None = None          # where in ``out`` a detail line may still go
    contents = False
    spans = topics.code_spans(lines)
    code = {k for a, z in spans for k in range(a + 1, z + 1)}
    ends = {z for _a, z in spans}
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip() == memory_entries.CONTENTS_OPEN:
            contents = True
        if contents:
            out.append(ln)
            contents = ln.strip() != memory_entries.CONTENTS_CLOSE
            i += 1
            continue
        b = by_start.get(i)
        if b is not None and i not in code:
            out.extend(b.lines)
            last_note = len(out)
            i = b.end + 1
            continue
        level = 0 if i in code else state_blocks.heading_level(ln)
        if i - 1 in ends and last_note is not None and ln[:1].isspace() and memory_entries._is_comment_only(ln):
            out.insert(last_note, ln)            # the hidden line of the note that holds the code
            last_note += 1
            i += 1
            continue
        if not ln.strip() or (level and (ln.strip() in sections or not _lonely(lines, i, level))) or (
                i not in code and (memory_entries._FORMAT_LINE_RE.match(ln)
                                or memory_entries._is_comment_only(ln)
                                or ln.strip() in (MOVED_LINE, "---")
                                or _known_pointer(ln, taken))):
            out.append(ln)
            if ln.strip():
                last_note = None
            i += 1
            continue
        if last_note is not None and (ln[:1].isspace() or i in code or ln.startswith(("```", "~~~"))):
            pad = "" if ln[:1].isspace() and not state_blocks._HEADING_RE.match(ln) else "    "
            out.insert(last_note, pad + ln)
            last_note += 1
            i += 1
            continue
        # A paragraph: up to a blank line, a heading or the next note.
        body = [re.sub(r"^\s*(?:#{1,6}\s+|[*+]\s+)?", "", ln)]
        i += 1
        while i < len(lines) and lines[i].strip() and i not in by_start and not level \
                and not state_blocks.heading_level(lines[i]) and not re.match(r"^[*+]\s", lines[i]):
            body.append(lines[i])
            i += 1
        out.append("- " + body[0])
        out.extend("    " + x.strip() if state_blocks._HEADING_RE.match("  " + x.strip())
                   else ("  " + x) for x in body[1:])
        last_note = len(out)
    return _stamped("\n".join(out), taken, day)


def _lonely(lines: list[str], i: int, level: int) -> bool:
    """A heading that holds the whole entry: nothing under it, and more than
    the name of a section."""
    return _could_be_entry(lines[i], level) and not _has_under(lines, i, level)


def _could_be_entry(line: str, level: int) -> bool:
    return level >= 2 and not memory_entries._SECTION_RE.match(line) \
        and (level >= 3 or memory_entries.est_tokens(state_blocks.heading_text(line)) > 12)


def _has_under(lines: list[str], i: int, level: int) -> bool:
    ln = next((ln for ln in lines[i + 1:] if ln.strip()), "")
    return bool(ln) and not 0 < state_blocks.heading_level(ln) <= level


def section_names(page: topics.Page, known) -> list[str]:
    """The headings of an old file that have something under them, or had
    (``known``). Once their notes are sorted away they look like an entry that
    is only a heading (``_lonely``), and are not one."""
    inside = {i for b in page.notes for i in range(b.start, b.end + 1)}
    return list(dict.fromkeys(
        ln.strip() for i, ln in enumerate(page.lines)
        if i not in inside and (level := state_blocks.heading_level(ln)) and _could_be_entry(ln, level)
        and (ln.strip() in known or _has_under(page.lines, i, level))))


def _known_pointer(line: str, taken: set[str]) -> bool:
    """A line that only says an entry went to the archive, when it is there."""
    if not memory_entries._is_pointer(line):
        return False
    m = memory_entries._POINTER_ID_RE.search(line)
    return bool(m and m.group(1) in taken)


def _stamped(text: str, taken: set[str], day: str) -> str:
    page = topics.parse_page(text.encode("utf-8"), "", "")
    entries = {b.start for b in _entries(page)}
    where = context_of(page)
    used: set[str] = set()
    out, at = [], 0
    for b in page.notes:
        out.extend(page.lines[at:b.start])
        at = b.end + 1
        note = b.lines
        if b.start in entries:
            labels: dict[str, str] = {}
            if not b.id or b.id in used:
                labels["id"] = memory_entries.new_entry_id(memory_entries._entry_title(b), taken)
                taken.add(labels["id"])
            if not b.created:
                m = memory_entries._ISO_DATE_RE.search(
                    b.text[:40] + " " + where.get(b.start, {}).get("section", ""))
                labels["created"] = m.group(0) if m and _is_day(m.group(0)) else \
                    where.get(b.start, {}).get("retired") or day
                labels["touched"] = b.fields.get("touched") or labels["created"]
            if labels:
                note = topics.set_labels(note, labels)
            used.add(labels.get("id") or b.id)
        out.extend(note)
    out.extend(page.lines[at:])
    return "\n".join([*page.head, *out])


def _is_day(text: str) -> bool:
    try:
        return date.fromisoformat(text) <= date.today()
    except ValueError:
        return False


def _plain_lines(text: str) -> list[str]:
    """The text's lines without layout, hidden lines or generated parts."""
    text = state_blocks._COMMENT_RE.sub("", text)
    out, contents = [], False
    for ln in text.split("\n"):
        if ln.strip() == memory_entries.CONTENTS_OPEN:
            contents = True
        if not contents and ln.strip():
            plain = " ".join(re.sub(r"^\s*(?:#{1,6}\s+|(?:[-*+]|\d+[.)])\s+)?", "", ln).split())
            if plain:
                out.append(plain)
        if ln.strip() == memory_entries.CONTENTS_CLOSE:
            contents = False
    return out


def check_same_text(before: str, after: str) -> None:
    left = _plain_lines(after)
    for ln in _plain_lines(before):
        if ln in left:
            left.remove(ln)
        else:
            raise MoveFailed(f"a line would be lost: {ln[:120]}")


# --- first use --------------------------------------------------------------

def _memory_files(workspace: str) -> list[str]:
    """Every memory file of the project, relative to ``orbital/``."""
    root = topics.orbital_dir(workspace)
    out = [f for f in (*LIVE, *ARCHIVES, *topics._STATUS_FILES, "INDEX.md", "ASKS.md",
                       _marker(), "retractions.md")
           if os.path.isfile(os.path.join(root, f))]
    for folder, keep in (("instructions", lambda n: n.endswith(".md")), ("sub_agents", None)):
        base = os.path.join(root, folder)
        if not os.path.isdir(base):
            continue
        if keep is not None:
            out += [f"{folder}/{n}" for n in sorted(os.listdir(base)) if keep(n)
                    and os.path.isfile(os.path.join(base, n))]
        else:
            out += [f"{folder}/{n}/MEMORY.md" for n in sorted(os.listdir(base))
                    if os.path.isfile(os.path.join(base, n, "MEMORY.md"))]
    # Topics are there already when only Orbital's bookkeeping was lost.
    for base, _dirs, names in os.walk(topics.topics_dir(workspace)):
        out += [os.path.relpath(os.path.join(base, n), root).replace(os.sep, "/")
                for n in sorted(names) if n.endswith(".md")]
    return out


def _marker() -> str:
    from agent_os.agent import memory_editor
    return memory_editor._MARKER_FILE


def back_up(workspace: str) -> str | None:
    """Copy the memory files to a folder of their own under
    ``orbital/backups/`` and read the copies back. Returns its path relative
    to ``orbital/``, None when there is nothing to copy. A copy that an
    earlier try made of the same files is used again."""
    root = topics.orbital_dir(workspace)
    files = {rel: topics._read_bytes(os.path.join(root, rel)) for rel in _memory_files(workspace)}
    if any(raw is None for raw in files.values()):
        raise MoveFailed("a memory file cannot be read")
    if not any(raw and (f in (*LIVE, *ARCHIVES, *topics._STATUS_FILES, "INDEX.md") or f.startswith("topics/"))
               for f, raw in files.items()):
        return None
    home = os.path.join(root, "backups")
    for n in sorted(os.listdir(home), reverse=True) if os.path.isdir(home) else []:
        if n.startswith(BACKUP_PREFIX) and not n.endswith(".tmp") and all(
                topics._read_bytes(os.path.join(home, n, rel)) == raw for rel, raw in files.items()):
            return f"backups/{n}"
    name = BACKUP_PREFIX + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    tmp = os.path.join(home, name + ".tmp")
    for rel, raw in files.items():
        target = os.path.join(tmp, *rel.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        if topics._read_bytes(target) != raw:
            raise MoveFailed(f"the backup of {rel} does not match")
    os.rename(tmp, os.path.join(home, name))
    return f"backups/{name}"


def _canonical_file(workspace: str, filename: str, taken: set[str], sections=()) -> None:
    def change():
        page = _page(workspace, filename)
        if not page.raw or not page.writable:
            return
        day = date.fromtimestamp(os.stat(page.path).st_mtime).isoformat()
        text = page.text
        new = canonical(text, taken, day=day, sections=sections)
        if new.rstrip("\n") != text.rstrip("\n"):
            check_same_text(text, new)
            topics._replace(page.path, page.raw, new)
    topics._retry(change)


def adopt(workspace: str) -> bool:
    """Change this project to topics; True when it now uses them. Raises
    nothing: on any trouble the project keeps working the old way."""
    if not topics.ENABLED or not workspace or not os.path.isdir(workspace):
        return False
    if topics.active(workspace):
        return True
    try:
        with topics.lock(workspace):
            backup = back_up(workspace)
            taken = topics.project_ids(workspace)
            for f in (*LIVE, *ARCHIVES):
                _canonical_file(workspace, f, taken)
            pending = {f: [b.id for b in old_notes(workspace, f)] for f in (*LIVE, *ARCHIVES)}
            topics.update_state(workspace, format=topics.FORMAT, adopted=memory_entries._today(),
                                backup=backup, pending={f: ids for f, ids in pending.items() if ids})
            settle(workspace)
            _used.add(os.path.realpath(workspace))
        logger.info("project memory of %s now uses topic files; %d old notes to sort, backup %s",
                    workspace, sum(map(len, pending.values())), backup)
        return True
    except Exception:  # noqa: BLE001 — the old way still works
        logger.warning("project memory of %s was not changed to topic files; it is tried again "
                       "at the next start", workspace, exc_info=True)
        return False


_used: set[str] = set()


def start(workspace: str) -> None:
    """The project is used for the first time since Orbital started: ``settle``."""
    key = os.path.realpath(workspace)
    if key not in _used:
        settle(workspace)
        _used.add(key)


def first_use(workspace: str | None) -> None:
    """Called when an agent is about to work in the project: change it to
    topics if it is not yet, once per run of Orbital bring all of it in order,
    and take in what others wrote since then. Never raises."""
    if not topics.ENABLED or not workspace:
        return
    try:
        if topics.active(workspace) or adopt(workspace):
            from agent_os.agent import topic_record
            start(workspace)
            topic_record.absorb(workspace)
    except Exception:  # noqa: BLE001 — the round goes on with the files as they are
        logger.warning("topic files of %s not brought in order", workspace, exc_info=True)


# --- keeping the old files' ledger ------------------------------------------

def pending(workspace: str) -> dict[str, list[str]]:
    """The old notes not sorted yet, by file, as they are on disk now."""
    known = topics.read_state(workspace).get("pending") or {}
    out = {}
    for f in (*LIVE, *ARCHIVES):
        page = _page(workspace, f)
        ids = [b.id for b in _entries(page) if b.id in set(known.get(f) or ())]
        if ids and page.writable:
            out[f] = ids
    return out


def pending_tokens(workspace: str) -> int:
    todo = pending(workspace)
    return int(sum(memory_entries.est_tokens(b.raw) for f, ids in todo.items()
                   for b in old_notes(workspace, f) if b.id in ids))


def _plain_text_lines(lines: list[str]) -> list[str]:
    """The lines outside an archive's generated contents table."""
    out, contents = [], False
    for ln in lines:
        contents |= ln.strip() == memory_entries.CONTENTS_OPEN
        if not contents:
            out.append(ln)
        contents &= ln.strip() != memory_entries.CONTENTS_CLOSE
    return out


def _is_text(line: str) -> bool:
    """Words somebody put between the notes: they wait to become a note of
    their own (``canonical``) and never go with the last one."""
    return bool(line.strip()) and not state_blocks.heading_level(line) and line.strip() not in (MOVED_LINE, "---") \
        and not memory_entries._is_pointer(line) and not memory_entries._is_comment_only(line) \
        and not line.startswith("<!--format ")


def remove_old(workspace: str, filename: str, notes, attrib: dict | None = None) -> None:
    """Take notes out of an old file; they are written elsewhere already. The
    last one leaves a line that says where they went."""
    keys = {topics.key(b) for b in notes}

    def change():
        page = _page(workspace, filename)
        if not page.raw or not page.writable:
            return
        if not topics.still_there(_entries(page), keys):
            return
        body = topics.remove_notes(page.body, keys)
        left = topics.parse_page(body.encode("utf-8"), filename, "")
        if not _entries(left) and not any(map(_is_text, _plain_text_lines(left.lines))):
            title = next((ln for ln in page.lines if state_blocks.heading_level(ln) == 1),
                         f"# {filename}")
            body, head = f"{title}\n\n{MOVED_LINE}\n", []
        else:
            head = page.head
        topics.write_page(page, body, head, attrib)
    with topics.lock(workspace):
        topics._retry(change)


def retire_old(workspace: str, filename: str, eid: str, page: str, new_id: str,
               attrib: dict | None = None) -> None:
    """A note still in an old file was replaced: it goes to the history of the
    topic its replacement is on."""
    note = next(b for b in old_notes(workspace, filename) if b.id == eid)
    topics.add_history(workspace, page, [topics.set_labels(
        note.lines, {"retired": memory_entries._today(), "replaced_by": new_id})], attrib=attrib)
    remove_old(workspace, filename, [note], attrib)


def moved_note(page: topics.Page, b: state_blocks.Block, where: dict[int, dict[str, str]],
               filename: str) -> list[str]:
    """An old note as it is written to a topic: the same words, with
    what its place in the old file said about it in its hidden line."""
    labels = {k: topics.clean_label(v, 200) for k, v in where.get(b.start, {}).items()
              if k not in b.fields}
    if "kind" not in b.fields:
        labels["kind"] = "decision" if filename.startswith("DECISIONS") else "lesson"
    lines = b.lines
    if not lines[0].startswith("- "):          # a numbered item in the old file
        lines = ["- " + lines[0][len(b.prefix):], *lines[1:]]
    return topics.set_labels(lines, labels)


def _parts_whole(parts: list[state_blocks.Block], original: state_blocks.Block) -> bool:
    """Do the pieces of a split note hold all its words, in order? Another
    piece may be left over: a stopped try cut the note elsewhere."""
    def flat(b) -> list[str]:
        return [w for w in topics.words(b).split() if w not in ("-", "*", "+")]
    want = flat(original)

    def covers(pos: int, left: list[list[str]]) -> bool:
        return pos == len(want) or any(
            covers(pos + len(p), left[:i] + left[i + 1:]) for i, p in enumerate(left)
            if p and p not in left[:i] and want[pos:pos + len(p)] == p)
    return covers(0, [flat(p) for p in parts])


def settle(workspace: str) -> None:
    """Bring old files and topics in step, without a model: take away what a
    stopped move left behind, send new notes in the old files to the tray and
    replaced ones to the topic that replaced them, then the usual upkeep.
    Before all that, the topics of a development build become folders."""
    from agent_os.agent import topic_pages
    with topics.lock(workspace):
        topic_pages.convert(workspace)
        t = topics.table(workspace)
        for p in t.places():
            t.read(p)
        t.by_others -= {p for p in t.by_others if p.startswith(topics._OLD)}      # taken in below
        state = topics.read_state(workspace)
        known = {f: list(ids) for f, ids in (state.get("pending") or {}).items()}
        had = {f: list(ids) for f, ids in known.items()}
        if not any(_page(workspace, f).raw for f in (*LIVE, *ARCHIVES)):
            topics.reconcile(workspace)
            return
        in_topics: dict[str, list[state_blocks.Block]] = {}
        live: dict[str, list[state_blocks.Block]] = {}         # by their words
        halves: dict[str, list[state_blocks.Block]] = {}
        # History files on their own too: a topic can have replaced notes only.
        shown = [*topics.pages(workspace), topics.read_page(workspace, topics.TRAY)]
        for p in shown:
            for b in p.notes:
                live.setdefault(topics.words(b), []).append(b)
        for p in (*shown, *(topics.read_history(workspace, n) for n in topics._history_names(workspace))):
            for b in p.notes:
                in_topics.setdefault(b.id or "", []).append(b)
                if b.fields.get("split_from"):
                    halves.setdefault(b.fields["split_from"], []).append(b)

        sections = dict(state.get("sections") or {})

        def moved(b: state_blocks.Block) -> bool:
            """Is it there itself, or is another live note that says the same
            and protects as much? One in history alone is no reason to go."""
            said = topics.words(b)
            return any(topics.words(x) == said and topics.protection(b) <= topics.protection(x)
                       for x in (*in_topics.get(b.id, ()), *live.get(said, ()))) \
                or (b.id in halves and _parts_whole(halves[b.id], b))
        for f in (*LIVE, *ARCHIVES):
            page = _page(workspace, f)
            if not page.raw or not page.writable:
                continue
            _canonical_file(workspace, f, topics.project_ids(workspace), sections.get(f, ()))
            page = _page(workspace, f)
            # Kept before any note leaves: afterwards the file cannot tell.
            names = section_names(page, sections.get(f, ()))
            if names != sections.get(f, []):
                sections = {k: v for k, v in {**sections, f: names}.items() if v}
                topics.update_state(workspace, sections=sections or None)
            where = context_of(page)
            done, fresh = [], []
            for b in _entries(page):
                first, *rest = b.content_lines
                if first[len(b.prefix):].strip() == MOVED_LINE:
                    # Our own line; an older Orbital makes a note of it.
                    if rest:
                        fresh.append(topics.make_note(re.sub(r"^\s*(?:[-*+]\s+)?", "", rest[0]), rest[1:]))
                    done.append(b)
                elif moved(b):
                    done.append(b)
                elif b.id not in known.get(f, ()):
                    if f in LIVE:
                        fresh.append(moved_note(page, b, where, f))
                        done.append(b)
                    else:
                        known.setdefault(f, []).append(b.id)
            if fresh:
                clash = [n for n in fresh if state_blocks.parse("\n".join(n))[1][0].id in in_topics]
                fresh = [topics.set_labels(n, {"id": None}) if n in clash else n for n in fresh]
                topics.add_notes(workspace, topics.TRAY, fresh)
            if done:
                remove_old(workspace, f, done)
        after_filing(workspace, known, had)
        topics.reconcile(workspace)


def after_filing(workspace: str, known: dict[str, list[str]], had: dict[str, list[str]], filed=()) -> None:
    """Old notes were moved: what follows without a model. ``known``: the ones
    still to sort, by file, some of which may have left; ``had``: what the
    bookkeeping says. ``filed``: notes that stand in a topic or the tray now.
    An old note that says the same and is no better protected goes, too."""
    said: dict[str, list[state_blocks.Block]] = {}
    for b in filed:
        said.setdefault(topics.words(b), []).append(b)
    for f in known if said else ():
        remove_old(workspace, f, [b for b in old_notes(workspace, f) if b.id in known[f] and any(
            topics.protection(b) <= topics.protection(x) for x in said.get(topics.words(b), ()))])
    _file_replaced(workspace, known)
    left = {f: {b.id for b in old_notes(workspace, f)} for f in known}      # read each file once
    known = {f: ids for f in known if (ids := [i for i in known[f] if i in left[f]])}
    if known != had:
        topics.update_state(workspace, pending=known or None)
    _drop_index_archive_lines(workspace)


def _file_replaced(workspace: str, known: dict[str, list[str]]) -> None:
    """An archived note whose replacement already has a topic belongs to that
    topic's history; no model is needed to say so."""
    t = topics.table(workspace)

    def topic_of(eid: str) -> str | None:
        """Where the note is, else where it was before it was replaced itself."""
        held = sorted((k.place for k in t.ids.get(eid, ()) if k.place != topics.TRAY),
                      key=lambda p: (p.startswith(topics._HISTORY), p))
        return next((n for p in held if (n := p.removeprefix(topics._HISTORY)) in t.shelves), None)
    for f in ARCHIVES:
        moved = bool(known.get(f))
        while moved:
            moved = False
            page = _page(workspace, f)
            if not page.writable:
                break
            where = context_of(page)
            by_topic: dict[str, list[state_blocks.Block]] = {}
            for b in _entries(page):
                topic = topic_of(where.get(b.start, {}).get("replaced_by", "") or b.fields.get("replaced_by", ""))
                if topic and b.id in known.get(f, ()):
                    by_topic.setdefault(topic, []).append(b)
            for topic, blocks in by_topic.items():
                topics.add_history(workspace, topic, [moved_note(page, b, where, f) for b in blocks],
                                   title=t.shelves[topic].title)
                moved = True
            if by_topic:
                remove_old(workspace, f, [b for bs in by_topic.values() for b in bs])


def _drop_index_archive_lines(workspace: str) -> None:
    """The index line of an archive goes once the archive is empty."""
    gone = [f for f in ARCHIVES if not old_notes(workspace, f)]
    path = topics.index_path(workspace)

    def change():
        page = topics.parse_page(topics._read_bytes(path), "INDEX", path)
        if not page.raw or not page.writable:
            return
        kept = [ln for ln in page.text.split("\n")
                if not any(re.match(rf"^\s*[-*]\s+`?(?:orbital/)?{re.escape(f)}`?\s", ln) for f in gone)]
        topics._replace(path, page.raw, "\n".join(kept))
    topics._retry(change)
