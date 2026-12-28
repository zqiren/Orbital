# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The end-of-round record in a project with topics.

The recording agent puts each new note in the topic it belongs to, or makes a
topic for it and says when to look there. A note for an unknown topic without
that line goes to the tray. Three ways in, one grammar: the reply form
(``record_reply``), the agent's own file tools, and Orbital's own agent, which
uses the reply form. A note is a bullet with indented label lines::

    - Never tag before CI is green: the tag builds what is there.
      kind: lesson
      before: tagging a release
      also: running-tests
      replaces: - Tag first, CI later.

``fold`` turns the label lines into the note's hidden line. They count in a
note that has a ``kind:`` line; ``before:`` and ``also:`` also without one when
the note comes by a record, so a person's own "before: lunch" stays text.

An agent may write a note where no agent is shown it (a loose file, a deeper
folder, the list). ``absorb`` moves those to the tray (``_strays``).
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
from dataclasses import replace

from agent_os.agent import memory_entries, state_blocks, topic_rules, topics
from agent_os.agent.project_paths import ProjectPaths
from agent_os.utils.text_io import read_text_lenient

logger = logging.getLogger(__name__)

#: A new note longer than this is sent back once to be shortened or split.
NOTE_TOKENS = 400

_LABEL_RE = re.compile(
    r"^\s+(?:- )?(kind|before|also|replaces|supersedes|unconfirmed)\s*[:：]\s*(\S.*?)\s*$", re.I)
_QUOTES = " \"'“”「」"
_LIST_ROW_RE = re.compile(r"→\s*`?(?:\.\./(?:[^`/]+/)?)?[^`/]+\.md`?\s*$")     # as Orbital builds one
_RULE_RE = re.compile(r"<rule(?:\s+covers\s*=\s*([\"'])([^\n]*?)\1)?\s*>(.*?)</rule\s*>", re.S | re.I)


# --- the message -----------------------------------------------------------

_NOTE_RULES = (
    "2. Was something learned that a later agent on this project would need and could\n"
    "not find out from the project's own files? Usually not; then write nothing. Not a\n"
    "note: the state of a branch or a build, a one-off measurement, anything a spec, a\n"
    "filing or the code already holds. Those belong in PROJECT_STATE.md if they matter\n"
    "now.\n"
    "One fact per note, with its reason. The first line states the fact, the action\n"
    "first, in one sentence; detail goes on the lines after it.\n"
    "Put the note in the topic it belongs to. If you know that topic already holds the\n"
    "fact, write nothing. If no topic fits, make a new one and say in one line when to\n"
    "look there.\n"
    "A note is one `- ` line, its detail indented under it, then these indented lines\n"
    "(leave out the ones that do not apply):\n"
    "  kind: lesson | decision | fact | file | rule (only what 3 below describes)\n"
    "  before: <only if doing an action does harm: that action, in a few words, as in\n"
    "    \"tagging a release\". It puts the note at the top of its topic's list. Most\n"
    "    notes, and decisions, have none>\n"
    "  also: <the name of a second topic that needs it too>\n"
    "  replaces: <the first line of an older note that this one makes wrong, word for\n"
    "    word. Only a note you saw in this conversation>\n"
    "  unconfirmed: yes   <if you inferred it and nobody confirmed it>\n"
)

_RULE_RULES = (
    "Did the user state a standing rule for this project in this conversation? Record it\n"
    "in the user's own words, copied exactly. Not a one-time wish (\"don't deploy today\"\n"
    "is status, with its end date), not your own lesson, and nothing you are unsure is a\n"
    "rule. Ask of it: does it apply to any task?\n"
    "- Yes: {always}\n"
    "- Only to one kind of work, and a topic's line in orbital/INDEX.md names that work: a\n"
    "  note in that topic with `kind: rule` that holds the user's words and nothing else. It\n"
    "  leads the topic's list.\n"
    "- No topic fits, or you cannot tell: as with yes. Never put a rule in the tray.\n"
)
_ALWAYS_REPLY = "a rule block, with what it covers."
_ALWAYS_TOOLS = ("one line in orbital/instructions/user_directives.md: the words, then the\n"
                 "  date and what it covers in brackets.")

_REPLY_TEXT = (
    "{opening} {files}\n"
    "{boundary}{extra}{index}{dead}{goals}"
    "Usually the answer is no and nothing is written.\n"
    "Your tools are closed in this step: do not call any. Write the record in your\n"
    "reply; Orbital writes it into the files.\n"
    "1. Did active work change? Bring orbital/PROJECT_STATE.md to what is true now: add\n"
    "the lines that are true now and remove every line below that no longer is. To\n"
    "change a line, remove it and add the new one. An entry leaves with its indented\n"
    "lines: give again the ones that still hold. One fact per line: what the work is,\n"
    "where it stands, what is next, which topic holds the detail. No dated history.\n"
    + _NOTE_RULES
    + "3. " + _RULE_RULES.replace("{always}", _ALWAYS_REPLY)
    + "A line in orbital/INDEX.md is only for a file or folder that many topics need:\n"
    + memory_entries.INDEX_LINE_RULE.replace("{", "{{").replace("}", "}}") +
    "{notes_rule}"
    "Reply with only this form, with only the blocks you need:\n"
    "<orbit-record>\n"
    "<add path=\"orbital/PROJECT_STATE.md\">\n"
    "## <the heading the lines belong under>\n"
    "- <a line that is true now>\n"
    "</add>\n"
    "<remove path=\"orbital/PROJECT_STATE.md\">\n"
    "- <a line that is no longer true, word for word>\n"
    "</remove>\n"
    "<add path=\"orbital/topics/<an existing topic>/\">\n"
    "- <the note>\n"
    "  kind: lesson\n"
    "  before: <the action it warns about>\n"
    "</add>\n"
    "<add path=\"orbital/topics/<a new topic>/\" when=\"Before <the work that needs it>\">\n"
    "- <the note>\n"
    "  kind: fact\n"
    "</add>\n"
    "<rule covers=\"<what it is about>\"><the user's words></rule>\n"
    "{notes_form}"
    "</orbit-record>\n"
    "{nothing}"
    "{key_headings}"
    "--- orbital/PROJECT_STATE.md now ---\n"
    "{state}"
    "{notes}"
)

_TOOLS_TEXT = (
    "[Orbital memory] Your last turn is ending. Decide whether anything durable\n"
    "happened in it. {files}\n"
    "{boundary}{index}{goals}"
    "Usually the answer is no and nothing is written.\n"
    "1. Did active work change? Update orbital/PROJECT_STATE.md so the next session\n"
    "starts from what is true now: overwrite stale lines in place, one fact per line,\n"
    "no dated history.\n"
    + _NOTE_RULES +
    "Each note is a new file in the topic's folder, orbital/topics/<topic>/<a short name>.md.\n"
    "A new topic is a new folder there with a _topic.md of one line that says when to look\n"
    "there (\"Before ...\"). Never edit a _list.md: Orbital builds it.\n"
    + "3. " + _RULE_RULES.replace("{always}", _ALWAYS_TOOLS) +
    "A line in orbital/INDEX.md, above its topics part, is only for a file or folder\n"
    "many topics need. Never edit between its topics markers: Orbital builds that.\n"
    "Never write the hidden <!--mem--> lines; Orbital adds them. Edit only the files\n"
    "named here, write only what you already know, then stop without further reply.\n"
    "If nothing durable happened, reply exactly: nothing to record\n"
)


def _absolute(text: str, memory_dir: str | None) -> str:
    if not memory_dir:
        return text
    base = topics.shown_path(memory_dir).rstrip("/") + "/"
    return re.sub(r"(?<![\w/])orbital/", lambda _m: base, text)


def reply_text(workspace: str, changed_files: list[str], *, goals_missing: bool = False,
               memory_dir: str | None = None, index_notes=None, record_files=None,
               boundary: str | None = None, notes=(), opening: str = "",
               extra: str = "") -> str:
    """The record message answered in the reply. Arguments as in
    ``record_reply.build_text``; ``opening`` and ``extra`` are what Orbital's
    own agent is told instead (its run, an automation's earlier lines)."""
    from agent_os.agent import loop, record_files as rf, record_reply as rr
    files = record_files or rf.RecordFiles.from_tools(changed_files)
    goals = loop._GOALS_DRAFT_TEXT.replace(
        "First, draft " + loop._GOALS_REL,
        "First, draft " + loop._GOALS_REL + " (in an add block)") if goals_missing else ""
    paths = ProjectPaths(workspace)
    key, _region = topics.split_index(read_text_lenient(paths.index))
    heads = rr._headings(key)
    state = memory_entries.inject_view(rr._read(paths.project_state), "state", rr.STATE_TOKENS)
    state = memory_entries.strip_format_header(state).strip("\n") if state else ""
    slot = "\x00%s\x00"
    text = _REPLY_TEXT.format(
        opening=opening or "[Orbital memory] Your last turn is ending. Decide whether anything "
                           "durable\nhappened in it.",
        files=rf.files_line(files, "turn") or "Files this turn changed: none",
        goals=goals, dead=rr._DEAD_LINES if rr.dead_index_lines(index_notes) else "",
        notes_rule=rr._NOTES_RULE if notes else "", notes_form=rr._NOTES_FORM if notes else "",
        nothing=rr._NOTES_NOTHING if notes else rr._NOTHING,
        key_headings="--- headings in orbital/INDEX.md ---\n" + "\n".join(heads) + "\n" if heads else "",
        **{k: slot % k for k in ("boundary", "extra", "index", "state", "notes")})
    text = _absolute(text, memory_dir)
    index_name = _absolute("orbital/INDEX.md", memory_dir)
    fills = {
        "boundary": boundary.rstrip("\n") + "\n" if boundary else "",
        "extra": extra.rstrip("\n") + "\n" if extra else "",
        "index": loop.render_index_notes(index_notes, index_name),
        "state": state or "(nothing recorded yet)",
        "notes": "".join(f"\n--- note {o.note.path} (by {o.note.agent}) ---\n{o.text}" for o in notes),
    }
    return re.sub("\x00(\\w+)\x00", lambda m: fills[m.group(1)], text)


def tools_text(workspace: str, changed_files: list[str], *, goals_missing: bool = False,
               memory_dir: str | None = None, index_notes=None, record_files=None,
               boundary: str | None = None) -> str:
    """The record message for an agent that edits the files itself."""
    from agent_os.agent import loop, record_files as rf
    files = record_files or rf.RecordFiles.from_tools(changed_files)
    text = _TOOLS_TEXT.format(
        files=rf.files_line(files, "turn") or "Files this turn changed: none",
        goals=loop._GOALS_DRAFT_TEXT if goals_missing else "",
        boundary="\x00boundary\x00", index="\x00index\x00")
    text = _absolute(text, memory_dir)
    fills = {
        "boundary": boundary.rstrip("\n") + "\n" if boundary else "",
        "index": loop.render_index_notes(index_notes, _absolute("orbital/INDEX.md", memory_dir)),
    }
    return re.sub("\x00(\\w+)\x00", lambda m: fills[m.group(1)], text)


# --- the grammar -----------------------------------------------------------

def folder_for(said: str) -> str:
    """The folder name of a new topic an agent calls ``said``. Made from that
    name alone, so the same name finds the topic again."""
    said = said.strip(" `/\\").replace("\\", "/").rsplit("/", 1)[-1]
    return topics.new_topic_name(said, said, ())


def topic_named(workspace: str, said: str, coming=()) -> str | None:
    """The topic an agent calls ``said``, or None. ``coming``: the folder
    names of topics its reply is about to make."""
    folder = folder_for(said)
    return topics.find_topic(workspace, said) or topics.find_topic(workspace, folder) or (
        folder if folder in coming else None)


def _topics_in(workspace: str, value: str, coming) -> list[str]:
    """The topics an ``also:`` line names. A name may hold spaces, and names
    may stand with only spaces between them."""
    out = []
    for part in filter(None, map(str.strip, re.split("[,，、]", value))):
        whole = topic_named(workspace, part, coming)
        # A folder with a space in its name cannot stand in the label, which splits at spaces.
        out += [whole] if whole and " " not in whole else [
            n for x in part.split() if (n := topic_named(workspace, x, coming)) and " " not in n]
    return [n for n in dict.fromkeys(out) if n != topics.TRAY]


def fold(workspace: str, note: list[str], coming=(), *, recorded: bool = False
         ) -> tuple[list[str], dict[str, str], str]:
    """``(the note without its label lines, the labels, the line or id it
    replaces)``. Without a ``kind:`` line it is unchanged, but for ``before:``
    and an ``also:`` that names a topic when the note is ``recorded``: a new
    one by an agent. ``coming``: see ``topic_named``."""
    found = [(i, m.group(1).lower(), m.group(2)) for i, ln in enumerate(note)
             if i and (m := _LABEL_RE.match(ln))]
    has_kind = any(k == "kind" for _i, k, _v in found)
    if not has_kind:
        found = [x for x in found if recorded and x[1] in ("before", "also")]
    labels: dict[str, str] = {}
    replaces, gone = "", set()
    for i, k, v in found:
        if k == "kind":
            if v.strip("`").lower() not in topics.KINDS:
                continue
            labels[k] = v.strip("`").lower()
        elif k == "before":
            labels[k] = topics.clean_label(v)
        elif k == "also":
            if names := _topics_in(workspace, v, coming):
                labels[k] = ",".join(names)
            elif not has_kind:
                continue
        elif k == "unconfirmed":
            if v.lower() not in ("no", "false", "否"):
                labels[k] = "yes"
        else:
            replaces = v
        gone.add(i)
    return [ln for i, ln in enumerate(note) if i not in gone], labels, replaces


def _find_replaced(workspace: str, wanted: str, own: set[str]) -> tuple[str, str] | None:
    """``(where, id)`` of the one note whose first line or id is ``wanted``.
    It may be the note's line in a list: with ``→ `file.md` `` after it, and
    cut with an ellipsis."""
    from agent_os.agent import topic_move
    quote = memory_entries._quote_key
    line = quote(re.sub(r"\s*→\s*`?[^`→]*\.md`?\s*$", "", wanted))
    said = {quote(wanted), quote(re.sub(r"\s+\([\w-]+\)$", "", wanted)), line}
    ident = wanted.strip().removeprefix("id:")
    hits = []
    for name in (*topics.topic_names(workspace), topics.TRAY):
        hits += [(name, b) for b in topics.read_page(workspace, name).notes]
    for f in topics._OLD_FILES:
        hits += [(f, b) for b in topic_move.old_notes(workspace, f)]
    hits = [(w, b.id, memory_entries._bullet_key(b)) for w, b in hits if b.id and b.id not in own]
    found = [h for h in hits if h[1] == ident or h[2] in said]
    start = line.removesuffix("…").rstrip()
    if not found and start and start != line:
        found = [h for h in hits if h[2].startswith(start)]
    return found[0][:2] if len(found) == 1 else None


def replace_old(workspace: str, page: str, new_id: str, wanted: str, attrib: dict | None = None) -> str:
    """Send the note ``wanted`` names to history, replaced by ``new_id`` in
    topic ``page``. "" when done, else why nothing moved."""
    from agent_os.agent import topic_move
    with topics.lock(workspace):
        hit = _find_replaced(workspace, wanted, {new_id})
        if hit is None:
            return f'no single note has the first line "{wanted[:120]}"; nothing was replaced'
        where, old = hit
        now = topics.locate(workspace, [old, new_id])
        if old in now and topic_rules.is_rule(now[old][1]) and not (
                new_id in now and topic_rules.is_rule(now[new_id][1])):
            return f"id:{old} is a rule of the user; only a newer rule of theirs replaces it"
        if where in topics._OLD_FILES:
            topic_move.retire_old(workspace, where, old, page, new_id, attrib)
        elif not topics.retire(workspace, old, replaced_by=new_id, attrib=attrib):
            return f"the file of id:{old} is read-only; nothing was replaced"
        b = next((b for b in topics.read_page(workspace, page).notes if b.id == new_id), None)
        if b is not None:
            ids = list(dict.fromkeys([*topics.split_ids(b.fields.get("replaces")), old]))
            topics.change_note(workspace, page, b, topics.set_labels(b.lines, {"replaces": ",".join(ids)}),
                               attrib=attrib)
    return ""


def _one_note(body: str) -> list[str] | None:
    """A file without a bullet but with a ``kind:`` line, as one note. None
    for any other text: it may be a person's."""
    lines = [ln for ln in body.split("\n") if ln.strip()]
    labels = [m for ln in lines if (m := _LABEL_RE.match("  " + ln))]
    first = next((i for i, ln in enumerate(lines) if not _LABEL_RE.match("  " + ln)), None)
    if first is None or not any(m.group(1).lower() == "kind" and m.group(2).strip("`").lower() in topics.KINDS
                                for m in labels):
        return None
    return topics.make_note(re.sub(r"^\s*#{1,6}\s+", "", lines[first]), lines[:first] + lines[first + 1:])


def not_kept(workspace: str, path: str, content: str) -> list[str]:
    """What to tell an agent whose tool just wrote ``content`` to ``path``:
    the notes in it that ``absorb`` did not keep there, because the project
    has a note with the same words, and where that one is."""
    name = topics.page_name_for_path(path, workspace) if topics.active(workspace) else None
    if name is None or name.partition("/")[2].startswith("_"):
        return []
    page = topics.parse_page(content.encode("utf-8"), "", path)
    wrote = page.notes or topics._notes_in("\n".join(_one_note(page.body) or []))[2]
    here = {topics.words(b) for b in topics._read_file(path).notes}
    out = []
    for b in wrote:
        said = topics.words(fold(workspace, b.lines)[0])
        if said in here or topics.words(b) in here:
            continue
        for topic in (*topics.topic_names(workspace), topics.TRAY):
            other = topics.read_page(workspace, topic)
            has = next((x for x in other.notes if topics.words(x) == said), None)
            if has is not None:
                at = os.path.relpath(other.file_of(has).path, os.path.dirname(topics.orbital_dir(workspace)))
                out.append(f'"{topics._first_line(b)[:120]}" was not kept in this file: the project already '
                           f"has this note in {topics.shown_path(at)}.")
                break
    return out


def label_new(workspace: str, path: str, content: str) -> str:
    """``content`` that Orbital's own tool is about to write to ``path``, with
    ``before:`` and ``also:`` of the notes that are new in it as labels. The
    tool gives every note its id, so ``absorb`` cannot tell the new ones."""
    name = topics.page_name_for_path(path, workspace) if topics.active(workspace) else None
    if name is None or name == topics.TRAY or name.partition("/")[2].startswith("_"):
        return content
    head, _fields, body = topics._header(content.replace("\r\n", "\n").replace("\r", "\n"))
    _body, lines, blocks = topics._notes_in(body)
    old = {memory_entries._bullet_key(b) for b in topics._read_file(path).notes}
    changed = False
    for b in reversed(blocks):
        if b.has_comment or memory_entries._bullet_key(b) in old:
            continue
        note, labels, _wanted = fold(workspace, b.lines, recorded=True)
        if labels and "kind" not in labels:            # with a kind ``absorb`` does it
            lines[b.start:b.end + 1] = topics.set_labels(note, labels)
            changed = True
    return "\n".join([*head, *lines]) if changed else content


# --- notes in a place no agent is shown -------------------------------------

def _md_files(folder: str, names) -> list[str]:
    return [p for n in sorted(names) if n.endswith(".md")
            and os.path.isfile(p := os.path.join(folder, n)) and not os.path.islink(p)]


def _strays(workspace: str) -> list[tuple[topics.Page, list]]:
    """``(file, its notes)`` for the ``- `` bullets an agent wrote to a loose
    file in ``topics/``, a folder inside a topic's, a file there whose name is
    not a note's, below the header of ``_topic.md``, or into ``_list.md``. Not
    ``history/``, a folder of another program (``.name``), a page of an
    unconverted project, or a file that may not be rewritten."""
    root = topics.topics_dir(workspace)
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return []
    out: list[tuple[topics.Page, list]] = []

    def take(page: topics.Page, notes) -> None:
        notes = [b for b in notes if b.prefix.startswith("-")]
        if notes and page.writable:
            out.append((page, notes))

    for path in _md_files(root, entries):
        page = topics._read_file(path)
        if page.name.lower() != topics.TRAY and page.fields.get("format") != "1":
            take(page, page.notes)
    for name in entries:
        folder = topics.topic_dir(workspace, name)
        if not topics._is_topic_name(name) or not os.path.isdir(folder):
            continue
        for at, subs, files in os.walk(folder):
            subs[:] = sorted(s for s in subs if s[0] != ".")
            for path in _md_files(at, files):
                file, top = os.path.basename(path).lower(), at == folder
                if top and file[0] not in "_.":
                    continue
                page = topics._read_file(path)
                notes = page.notes
                if file == "_list.md":
                    # A line with a file behind it is Orbital's, also when that note is gone or
                    # reworded by now.
                    notes = [b for b in notes if not _LIST_ROW_RE.search(b.content_lines[0])
                             and b.text != "No notes yet."]
                if top and notes and file in ("_list.md", "_topic.md"):
                    topic = topics.read_page(workspace, name)
                    if file == "_list.md":
                        page.writable = topic.writable         # is it built anew?
                        shown = {topics.clean_label(topics._first_line(b), size) for b in topic.notes
                                 for size in (topics.LIST_LINE_CHARS, len(b.raw))}
                        notes = [b for b in notes if len(b.content_lines) > 1
                                 or " ".join(topics._first_line(b).split()) not in shown]
                    else:                # the line that says when to look there is no note
                        head = topic.head or topics.header_lines(topic.title, topic.fields.get("when", ""))
                        page, notes = replace(topic, files=None, head=head), topics._notes_in(topic.body)[2]
                take(page, notes)
    return out


def _bring_in(workspace: str) -> None:
    """Move the ``_strays`` to the tray: written there first, then taken away
    where they were. A file with nothing else, or only headings, goes."""
    strays = _strays(workspace)
    taken = topics.project_ids(workspace) if strays else set()
    for page, notes in strays:
        taken.update(topics.add_notes(workspace, topics.TRAY, [
            topics.set_labels(b.lines, {"id": None}) if b.id in taken else b.lines for b in notes]))
        if page.path == topics.page_path(workspace, os.path.basename(os.path.dirname(page.path))):
            continue                                   # a topic's list: built anew just now
        body = topics.remove_notes(page.body, {topics.key(b) for b in notes})
        with contextlib.suppress(topics.Changed):      # the next record takes them away
            if os.path.basename(page.path) == "_topic.md" or any(
                    ln.strip() and not state_blocks.heading_level(ln) for ln in body.split("\n")):
                topics.write_page(page, body)
            else:
                topics._remove(page.path, page.raw)
    if strays:
        logger.info("memory record: notes from %d file(s) no agent is shown went to the tray", len(strays))


def _versions(path: str):
    """``(version, bytes or None)`` of a file in the file history, the newest first."""
    from agent_os import history
    svc = history.active()
    proj, rel = (svc.project_for_path(path) if svc else None) or (None, "")
    if proj is None or proj.store is None:
        return
    for v in reversed(proj.store.versions_for(rel)):
        yield v, proj.store._safe_blob(v.get("sha"))


def _by_hand(f: topics.Page) -> bool:
    """Does the file history say that no agent wrote ``f`` as it is now?"""
    v, data = next(_versions(f.path), ({}, None))
    return data == f.raw and (v.get("attrib") or {}).get("kind") in ("user", "outside")


def _keep_overwritten(workspace: str, topic: topics.Page, f: topics.Page) -> set[str]:
    """An agent's own tool wrote a new note over file ``f``: a note that stood
    there and is nowhere now goes to the topic's history, and one that only
    changed below its first line gets its hidden line back, as with Orbital's
    own tool (``topics.on_write``). Returns the ids of the notes before."""
    if all(b.id for b in f.notes):
        return set()
    was = None
    for _v, data in _versions(f.path):
        if data is None:                               # there was no file before this one
            return set()
        if data != f.raw:
            was = topics.parse_page(data, f.name, f.path)
            if any(b.id for b in was.notes):
                break
    else:
        return set()
    ids = topics.project_ids(workspace)
    body = topics.stamp_notes(f.body, set(ids), today=memory_entries._today(), prev=was.body)
    ids |= {b.id for b in topics._notes_in(body)[2]}
    gone = [b for b in was.notes if b.id and b.id not in ids]
    if gone:
        # Not one the agent wrote anew elsewhere.
        live = {topics.words(b) for n in (*topics.topic_names(workspace), topics.TRAY)
                for b in topics.read_page(workspace, n).notes}
        topics.add_history(workspace, topic.name, [
            topics.set_labels(b.lines, {"retired": memory_entries._today()})
            for b in gone if topics.words(b) not in live], title=topic.title)
    topics.write_page(f, body)
    return {b.id for b in was.notes if b.id}


def absorb(workspace: str) -> None:
    """After agents wrote notes with their own tools: a note in a place no
    agent is shown goes to the tray, a file that is one note without its
    bullet gets it, a note written over is kept in history, label lines become
    the hidden line, a note whose words the project already has is not kept a
    second time, and a note that says what it replaces does so."""
    with topics.lock(workspace):
        names = (*topics.topic_names(workspace), topics.TRAY)
        known = {b.id for n in names for b in topics.read_page(workspace, n).notes if b.id}
        try:
            _bring_in(workspace)
        except topics.ReadOnly:
            logger.warning("memory record: notes stay where no agent is shown them; the tray cannot be written")
        by_hand: set[str] = set()
        have: set[str] = set()
        rules: set[str] = set()            # a rule in the words of a note is still a new rule
        new = []
        for name in names:
            page = topics.read_page(workspace, name)
            for f in (page.files or ()) if page.writable else ():
                if not all(b.id for b in f.notes) and _by_hand(f):
                    by_hand.add(f.path)
                if f.writable and not f.notes and (note := _one_note(f.body)):
                    with contextlib.suppress(topics.Changed):      # the next record sees it
                        topics.write_page(f, "\n".join(note))
            for f in topics.read_page(workspace, name).files or () if page.writable else ():
                with contextlib.suppress(topics.Changed, topics.ReadOnly):
                    if f.writable:
                        known |= _keep_overwritten(workspace, page, f)
            topics.stamp_page(workspace, name)
            page = topics.read_page(workspace, name)
            for b in page.notes:
                # With a hidden kind it is labelled already: its lines are its words.
                note, labels, wanted = (b.lines, {}, "") if b.fields.get("kind") else fold(
                    workspace, b.lines, recorded=name != topics.TRAY and b.id not in known
                    and page.file_of(b).path not in by_hand)
                if (b.id in known and not labels and not wanted) or not (
                        page.writable and page.file_of(b).writable):
                    (rules if topic_rules.is_rule(b) else have).add(topics.words(b))
                else:
                    new.append((name, b, note, labels, wanted))
        for name, b, note, labels, wanted in new:
            try:
                said, rule = topics.words(note), "rule" in (labels.get("kind"), b.fields.get("kind"))
                if said in rules or (said in have and not rule):
                    topics.drop_notes(workspace, name, [b])
                    continue
                (rules if rule else have).add(said)
                if labels or wanted:
                    topics.change_note(workspace, name, b, topics.set_labels(note, labels))
            except topics.Changed:
                continue                   # edited this moment; the next record sees it
            if wanted and (why := replace_old(workspace, name, b.id, wanted)):
                logger.info("memory record (%s): %s", name, why)
        try:
            topic_rules.tray_to_always(workspace)
        except topics.ReadOnly:
            logger.warning("memory record: a rule stays in the tray; user_directives.md cannot be written")
        topics.reconcile(workspace)


# --- applying a reply ------------------------------------------------------

def rules_in(body: str) -> list[tuple[str, str]]:
    return [(" ".join(words.split()).strip(_QUOTES), topics.clean_label(covers))
            for _q, covers, words in _RULE_RE.findall(body) if words.strip()]


def too_long(blocks) -> list[str]:
    """First lines of the notes in topic ``blocks`` that are over the limit."""
    out = []
    for lines in blocks:
        for b in topics._notes_in("\n".join(lines))[2]:
            if any((m := _LABEL_RE.match(ln)) and m.group(1).lower() == "kind" and m.group(2).strip("`").lower() == "rule"
                   for ln in b.content_lines[1:]):
                continue                       # the user's words are never shortened
            if memory_entries.est_tokens("\n".join(b.content_lines)) > NOTE_TOKENS:
                out.append(b.content_lines[0][:120])
    return out


def add_from_reply(workspace: str, said_name: str, lines: list[str], *, agent: str,
                   session_id: str | None, attrib: dict, when: str = "", today: str | None = None,
                   user_texts=(), always: list[tuple[str, str]] | None = None,
                   coming=()) -> tuple[str, int, list[str]]:
    """The notes of one add block into the topic the agent named: ``(the topic
    or the tray, how many, remarks)``. A topic that does not exist is made with
    its first note when the block says ``when`` to look there; without that the
    notes go to the tray. A note whose words the project already has is not
    added again. A rule has to be in the user's words, else it is an ordinary
    note; one that has no topic to go to is added to ``always`` for
    ``add_rules``. ``coming``: the folder names of the topics the whole reply
    makes, which an ``also:`` may name."""
    heard = [topic_rules.plain(t) for t in user_texts]
    always = [] if always is None else always
    said: list[str] = []
    _body, _all, blocks = topics._notes_in("\n".join(_as_notes(lines)))
    added = 0
    with topics.lock(workspace):
        name = topic_named(workspace, said_name) or (folder_for(said_name) if when else topics.TRAY)
        if name != topics.TRAY and not topics.read_page(workspace, name).writable:
            said.append(f"topic {name} is read-only for this version; the note went to the tray")
            name = topics.TRAY
        have = {topics.words(b) for n in (*topics.topic_names(workspace), topics.TRAY)
                for b in topics.read_page(workspace, n).notes}
        for b in blocks:
            note, labels, wanted = fold(workspace, b.content_lines, coming, recorded=True)
            labels = {k: v for k, v in labels.items() if not (k == "also" and v == name)}
            if labels.get("kind") == "rule":
                words = topics.words(note).strip(_QUOTES)
                if not any(topic_rules.plain(words) in t for t in heard):
                    said.append(f'"{words[:120]}" is not in the user\'s messages; kept as a note, not as a rule')
                    del labels["kind"]
                elif name == topics.TRAY:
                    always.append((words, ""))
                    continue
                elif topic_rules.plain(words) in {*map(topic_rules.plain, _always(workspace)),
                                                  *topic_rules.on_topics(workspace)}:
                    continue
                elif len(note) == 1:
                    note = ["- " + words]
            if labels.get("kind") != "rule" and topics.words(note) in have:
                continue
            stamp = topics.make_note(note[0][len(b.prefix):], note[1:], by=agent,
                                     session=session_id or "", **labels)
            ids = topics.add_notes(workspace, name, [stamp], attrib=attrib, today=today,
                                   title=said_name.replace("-", " "), when=when)
            have.add(topics.words(note))
            added += 1
            if wanted and (why := replace_old(workspace, name, ids[0], wanted, attrib)):
                said.append(why)
    return name, added, said


def _as_notes(lines: list[str]) -> list[str]:
    """Plain paragraphs in an add block become notes; headings are dropped
    (a note has none)."""
    out: list[str] = []
    spans = topics.code_spans(lines)
    first = {a for a, _z in spans if not state_blocks.is_bullet_line(lines[a])}
    code = {k for a, z in spans for k in range(a + 1, z + 1)}
    for i, ln in enumerate(lines):
        if out and (i in first or i in code):
            while i in first and len(out) > 1 and not out[-1].strip():
                out.pop()                          # code after a blank line belongs to the note above it
            out.append(ln if ln[:1].isspace() or not ln.strip() else "    " + ln)
            continue
        if state_blocks.heading_level(ln):
            continue
        if ln.strip() and not ln[:1].isspace() and not state_blocks.is_bullet_line(ln):
            ln = "- " + re.sub(r"^[*+]\s+", "", ln)
        out.append(ln)
    return out


def _always(workspace: str) -> list[str]:
    """The rules in user_directives.md, and its other lines."""
    path = ProjectPaths(workspace).user_directives
    page = topics.parse_page(topics._read_bytes(path), "", path)
    return [*map(topics.words, page.notes), *(ln for ln in page.text.split("\n") if ln.strip())]


def add_rules(workspace: str, rules: list[tuple[str, str]], user_texts: list[str], *,
              attrib: dict, today: str | None = None) -> tuple[int, list[str]]:
    """Append the user's standing rules to user_directives.md, in their words:
    a rule whose words no message of theirs holds is refused."""
    plain = topic_rules.plain
    said, new = [], []
    path = ProjectPaths(workspace).user_directives
    heard = [plain(t) for t in user_texts]
    with topics.lock(workspace):
        def change():
            del said[:], new[:]
            raw = topics._read_bytes(path)
            page = topics.parse_page(raw, "user_directives", path)
            if not page.writable:
                said.append("user_directives.md cannot be written; the rule was not added")
                return 0
            have = {*map(plain, _always(workspace)), *topic_rules.on_topics(workspace)}
            for words, covers in rules:
                if not any(plain(words) in t for t in heard):
                    said.append(f'"{words[:120]}" is not in the user\'s messages; not added as a rule')
                elif plain(words) not in have:
                    note = f"Added {today or memory_entries._today()}" + (f", about {covers}" if covers else "")
                    new.append(f"- {words} ({note}.)")
                    have.add(plain(words))
            if new:
                text = page.text.rstrip("\n")
                topics._replace(path, raw, (text + "\n" if text else "") + "\n".join(new), attrib)
            return len(new)
        return topics._retry(change), said
