# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The end-of-round record in a project with topics.

The rules and the form are one section, "Recording", sent once with the working
rules (``recording``); the request of a round is a few lines (``reply_text``,
``tools_text``). The recording agent puts each new note in the topic it belongs to, or makes a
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
    "  also: <a second topic, only if needed at a moment it names and this one does not; most have none>\n"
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

_RECORDING_HEAD = (
    "## Recording\n"
    "For when a message that starts with \"[Orbital memory]\" or \"[MEMORY]\" asks what to\n"
    "record, and only then. Below, \"this message\" is that one.\n"
    "Usually the answer is no and nothing is written.\n"
)

_REPLY_RULES = (
    _RECORDING_HEAD +
    "1. Did active work change? Bring orbital/PROJECT_STATE.md to what is true now. One\n"
    "fact per line: what the work is, where it stands, what is next, which topic holds\n"
    "the detail. No dated history.\n"
    "Status: add the lines that are true now. To take out or replace an entry, name it by\n"
    "its `id:` when this message shows one, else quote the whole entry with its indented\n"
    "lines. Give again the lines that still hold.\n"
    + _NOTE_RULES +
    "If the work showed that a note you saw in this conversation is wrong (the code changed,\n"
    "the user said otherwise) and no new note replaces it, take it out with a remove block.\n"
    "Not because it is old or was not needed.\n"
    + "3. " + _RULE_RULES.replace("{always}", _ALWAYS_REPLY)
    + "A line in orbital/INDEX.md is only for a file or folder that many topics need:\n"
    + memory_entries.INDEX_LINE_RULE +
    "The form, with only the blocks you need. Orbital writes it into the files:\n"
    "<orbit-record>\n"
    "<add path=\"orbital/PROJECT_STATE.md\">\n"
    "## <the heading the lines belong under>\n"
    "- <a line that is true now>\n"
    "</add>\n"
    "<remove path=\"orbital/PROJECT_STATE.md\">\n"
    "- <id:… of an entry that is no longer true, else the whole entry, word for word>\n"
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
    "<remove path=\"orbital/topics/<topic>/\">\n"
    "- <the first line of a note that is no longer true, word for word>\n"
    "</remove>\n"
    "<rule covers=\"<what it is about>\"><the user's words></rule>\n"
    "</orbit-record>"
)

_TOOLS_RULES = (
    _RECORDING_HEAD +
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
    "named here, write only what you already know, then stop without further reply."
)

_REPLY_END = ("Record what lasts by the \"Recording\" rules. Tools are closed: answer in the <orbit-record> "
              "form, or reply exactly: nothing to record")
_TOOLS_END = ("Record what lasts by the \"Recording\" rules. Edit the files, or reply exactly: "
              "nothing to record")
_OPENING = "[Orbital memory] Your last turn is ending."

#: The chat's own status entries a request shows.
OWN_ENTRIES = 2


def _absolute(text: str, memory_dir: str | None) -> str:
    if not memory_dir:
        return text
    base = topics.shown_path(memory_dir).rstrip("/") + "/"
    return re.sub(r"(?<![\w/])orbital/", lambda _m: base, text)


def recording(workspace: str, *, reply: bool) -> str:
    """The "Recording" section: the rules and the form, sent once with the
    working rules (Orbital's own agent: its start row). ``reply``: the record
    is given in the reply; else the agent edits the files."""
    return _absolute(_REPLY_RULES if reply else _TOOLS_RULES, topics.orbital_dir(workspace))


def shown_entries(blocks) -> list[str]:
    """Status entries whole, each with the id it can be taken out by."""
    return ["\n".join([f"{b.prefix}id:{b.id} {b.content_lines[0][len(b.prefix):]}", *b.content_lines[1:]])
            for b in blocks if b.id and b.content_lines]


def _own_entries(workspace: str, session_id: str | None) -> list[str]:
    """The newest status entries this chat wrote (``record_reply._write``)."""
    text = read_text_lenient(ProjectPaths(workspace).project_state) if session_id else None
    own = [b for b in state_blocks.parse(text or "")[1] if b.fields.get("session") == session_id]
    own.sort(key=lambda b: memory_entries._recency_key(b, b.start))
    return shown_entries(own[-OWN_ENTRIES:])


def _request(changed_files: list[str], end: str, *, goals: str, memory_dir: str | None, index_notes,
             record_files, boundary: str | None, opening: str = "", dead: str = "", extra: str = "",
             entries=(), rules: str = "") -> str:
    """The record message of one round. Lines that do not apply are left out."""
    from agent_os.agent import loop, record_files as rf
    files = rf.files_line(record_files or rf.RecordFiles.from_tools(changed_files), "turn")
    index = loop.render_index_notes(index_notes, _absolute("orbital/INDEX.md", memory_dir)).replace(
        "the INDEX rule in this message", "the Recording rules")
    lines = [f"{opening or _OPENING} {files or 'Files this turn changed: none'}.",
             boundary, extra, index, dead, _absolute(goals, memory_dir),
             "\n".join(["Status entries this chat wrote:", *entries]) if entries else "", end]
    text = "\n".join(part.rstrip("\n") for part in lines if part)
    # The tag stays first: it tells Orbital's own messages from the user's.
    return f"[Orbital memory] {rules}\n\n{text}" if rules else text


def reply_text(workspace: str, changed_files: list[str], *, goals_missing: bool = False,
               memory_dir: str | None = None, index_notes=None, record_files=None,
               boundary: str | None = None, opening: str = "", extra: str = "",
               session_id: str | None = None, rules: str = "") -> str:
    """The record message answered in the reply. Arguments as in
    ``record_reply.build_text``; ``opening`` and ``extra`` are what Orbital's
    own agent is told instead (its run, an automation's earlier lines).
    ``session_id``: the chat, whose newest status entries are shown.
    ``rules``: the "Recording" section, for an agent that was not sent it."""
    from agent_os.agent import loop, record_reply as rr
    goals = loop._GOALS_DRAFT_TEXT.replace(
        "First, draft " + loop._GOALS_REL,
        "First, draft " + loop._GOALS_REL + " (in an add block)") if goals_missing else ""
    return _request(changed_files, _REPLY_END, goals=goals, memory_dir=memory_dir, index_notes=index_notes,
                    record_files=record_files, boundary=boundary, opening=opening, extra=extra,
                    dead=rr._DEAD_LINES if rr.dead_index_lines(index_notes) else "",
                    entries=[e for e in _own_entries(workspace, session_id) if e not in extra], rules=rules)


def tools_text(changed_files: list[str], *, goals_missing: bool = False,
               memory_dir: str | None = None, index_notes=None, record_files=None,
               boundary: str | None = None, rules: str = "") -> str:
    """The record message for an agent that edits the files itself."""
    from agent_os.agent import loop
    return _request(changed_files, _TOOLS_END, goals=loop._GOALS_DRAFT_TEXT if goals_missing else "",
                    memory_dir=memory_dir, index_notes=index_notes, record_files=record_files,
                    boundary=boundary, rules=rules)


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


def _find_replaced(workspace: str, wanted: str, own: set[str], topic: str = "") -> tuple[str, str] | None:
    """``(where, id)`` of the one note whose first line or id is ``wanted``.
    It may be the note's line in a list: with ``→ `file.md` `` after it, and
    cut with an ellipsis. ``topic``: only a note there, as it is on disk now,
    and no word of the line is left out."""
    from agent_os.agent import topic_move
    quote = memory_entries._quote_key
    line = quote(re.sub(r"\s*→\s*`?[^`→]*\.md`?\s*$", "", wanted))
    said = {quote(wanted), line} | ({quote(re.sub(r"\s+\([\w-]+\)$", "", wanted))} if not topic else set())
    ident = re.sub(r"^[-*+]\s+", "", wanted.strip()).removeprefix("id:")
    table = topics.table(workspace)
    if topic:
        table.read(topic)
    hits = [(k.place, k.id, k.line) for k in table.notes()
            if (k.place == topic if topic else not k.place.startswith(topics._HISTORY))]
    for f in topics._OLD_FILES if not topic else ():
        hits += [(f, b.id, memory_entries._bullet_key(b)) for b in topic_move.old_notes(workspace, f)]
    hits = [h for h in hits if h[1] and h[1] not in own]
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
            return f"the file of id:{old} or its topic's history cannot be written; nothing was replaced"
        now = topics.locate(workspace, [new_id])
        if new_id in now:
            b = now[new_id][1]
            ids = list(dict.fromkeys([*topics.split_ids(b.fields.get("replaces")), old]))
            topics.change_note(workspace, page, b, topics.set_labels(b.lines, {"replaces": ",".join(ids)}),
                               attrib=attrib)
    return ""


def note_named(workspace: str, said_topic: str, wanted: str) -> str | None:
    """The id of the one note in the topic an agent calls ``said_topic`` whose
    first line or id is ``wanted``."""
    with topics.lock(workspace):
        name = topic_named(workspace, said_topic)
        hit = _find_replaced(workspace, wanted, set(), name) if name else None
    return hit[1] if hit else None


def take_out(workspace: str, eid: str, kept, attrib: dict | None = None) -> tuple[str, str]:
    """Send note ``eid``, which an agent found wrong, to history with nothing
    in its place: ``(the topic it left, "")``, else ``("", why nothing
    moved)``. ``kept``: see ``add_from_reply``."""
    with topics.lock(workspace):
        where, b = topics.locate(workspace, [eid]).get(eid, ("", None))
        if b is None:
            return "", f"id:{eid} is in no topic any more; nothing was taken out"
        if topics.words(b) in kept:
            return "", f"id:{eid} says what this record adds; nothing was taken out"
        if topic_rules.is_rule(b):
            return "", f"id:{eid} is a rule of the user; only a newer rule of theirs replaces it"
        if not topics.retire(workspace, eid, attrib=attrib):
            return "", f"the file of id:{eid} or its topic's history cannot be written; nothing was taken out"
    return where, ""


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
        if has := topics.standing(workspace, said):
            at = os.path.relpath(topics._note_file(workspace, *has[0].path), os.path.dirname(topics.orbital_dir(workspace)))
            out.append(f'"{topics._first_line(b)[:120]}" was not kept in this file: the project already '
                       f"has this note in {topics.shown_path(at)}.")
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


def _strays(workspace: str, places=None) -> list[tuple[topics.Page, list]]:
    """``(file, its notes)`` for the ``- `` bullets an agent wrote, in the
    ``places`` others changed since the last look, to a loose
    file in ``topics/``, a folder inside a topic's, a file there whose name is
    not a note's, below the header of ``_topic.md``, or into a list. Not
    ``history/``, a folder of another program (``.name``), a page of an
    unconverted project, or a file that may not be rewritten."""
    root = topics.topics_dir(workspace)
    if places is None:
        with topics.lock(workspace):
            places = topics.table(workspace).changed()
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return []
    out: list[tuple[topics.Page, list]] = []

    def take(page: topics.Page, notes) -> None:
        notes = [b for b in notes if b.prefix.startswith("-")]
        if notes and page.writable:
            out.append((page, notes))

    for path in _md_files(root, entries) if topics._LOOSE in places else ():
        page = topics._read_file(path)
        if topics.is_built(os.path.basename(path)):    # the list of all topics is written anew
            take(page, [b for b in page.notes if not topics._TOPIC_LINE_RE.search(b.content_lines[0])])
        elif page.name.lower() != topics.TRAY and page.fields.get("format") != "1":
            take(page, page.notes)
    for name in entries:
        folder = topics.topic_dir(workspace, name)
        if name not in places or not topics._is_topic_name(name) or not os.path.isdir(folder):
            continue
        for at, subs, files in os.walk(folder):
            subs[:] = sorted(s for s in subs if s[0] != ".")
            for path in _md_files(at, files):
                file, top = os.path.basename(path).lower(), at == folder
                if top and file[0] not in "_.":
                    continue
                page = topics._read_file(path)
                notes, built = page.notes, topics.is_built(file)
                if built:
                    # A line with a file behind it is Orbital's, also when that note is gone or
                    # reworded by now.
                    notes = [b for b in notes if not _LIST_ROW_RE.search(b.content_lines[0])
                             and b.text != "No notes yet."]
                if top and notes and (built or file == "_topic.md"):
                    topic = topics.read_page(workspace, name)
                    if built:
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


def _bring_in(workspace: str, places) -> bool:
    """Move the ``_strays`` to the tray: written there first, then taken away
    where they were. A file with nothing else, or only headings, goes."""
    strays = _strays(workspace, places)
    taken = topics.project_ids(workspace) if strays else set()
    for page, notes in strays:
        taken.update(topics.add_notes(workspace, topics.TRAY, [
            topics.set_labels(b.lines, {"id": None}) if b.id in taken else b.lines for b in notes]))
        if topics.is_rebuilt(workspace, page.path):
            continue
        body = topics.remove_notes(page.body, {topics.key(b) for b in notes})
        with contextlib.suppress(topics.Changed):      # the next record takes them away
            if os.path.basename(page.path) == "_topic.md" or any(
                    ln.strip() and not state_blocks.heading_level(ln) for ln in body.split("\n")):
                topics.write_page(page, body)
            else:
                topics._remove(page.path, page.raw)
    if strays:
        logger.info("memory record: notes from %d file(s) no agent is shown went to the tray", len(strays))
    return bool(strays)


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
        topics.add_history(workspace, topic.name, [
            topics.set_labels(b.lines, {"retired": memory_entries._today()})
            for b in gone if not topics.standing(workspace, topics.words(b))], title=topic.title)
    topics.write_page(f, body)
    return {b.id for b in was.notes if b.id}


def absorb(workspace: str, places=None) -> None:
    """After agents wrote notes with their own tools: a note in a place no
    agent is shown goes to the tray, a file that is one note without its
    bullet gets it, a note written over is kept in history, label lines become
    the hidden line, a note whose words the project already has is not kept a
    second time, and a note that says what it replaces does so.

    ``places``: the topics Orbital's own tool wrote for the agent. Without it
    those are looked up that somebody else changed since the last time."""
    from agent_os.agent import topic_move
    with topics.lock(workspace):
        t = topics.table(workspace)
        places = t.changed() if places is None else list(places)
        t.accept(places)
        try:
            _take_in(workspace, places)
            if any(p.startswith(topics._OLD) for p in places):
                topic_move.settle(workspace)
            else:
                topics.refresh(workspace, places)
        except BaseException:
            t.by_others.update(places)
            raise


def _take_in(workspace: str, places: list[str]) -> None:
    """``absorb`` for the topics in ``places``; the tray is added when a note
    went there."""
    t = topics.table(workspace)
    known = {k.id for p in places if p in t.shelves for k in t.shelves[p].notes if k.id}
    try:
        if _bring_in(workspace, places) and topics.TRAY not in places:
            places.append(topics.TRAY)
    except topics.ReadOnly:
        logger.warning("memory record: notes stay where no agent is shown them; the tray cannot be written")
    names = [s.name for s in (*t.topics(), *filter(None, [t.shelves.get(topics.TRAY)])) if s.name in places]
    by_hand: set[str] = set()
    new = []
    for name in names:
        page = topics.read_page(workspace, name)
        bare = [f for f in page.files or () if page.writable and f.writable and not f.notes and _one_note(f.body)]
        for f in bare:
            with contextlib.suppress(topics.Changed):          # the next record sees it
                topics.write_page(f, "\n".join(_one_note(f.body)))
        if bare:
            page = topics.read_page(workspace, name)
        if any(not b.id for b in page.notes):
            for f in (page.files or ()) if page.writable else ():
                if not all(b.id for b in f.notes) and _by_hand(f):
                    by_hand.add(f.path)
                with contextlib.suppress(topics.Changed, topics.ReadOnly):
                    if f.writable:
                        known |= _keep_overwritten(workspace, page, f)
            topics.stamp_page(workspace, name)
            page = topics.read_page(workspace, name)
        for b, f in zip(page.notes, page.files_of(page.notes)):
            # With a hidden kind it is labelled already: its lines are its words.
            note, labels, wanted = (b.lines, {}, "") if b.fields.get("kind") else fold(
                workspace, b.lines, recorded=name != topics.TRAY and b.id not in known and f.path not in by_hand)
            if (b.id not in known or labels or wanted) and page.writable and f.writable:
                new.append((name, b, note, labels, wanted))
    topics._rebuild(workspace, names)
    # What the project says already: not one of the new ones, and a rule in
    # the words of a note is still a new rule.
    late = {b.id for _n, b, *_rest in new}

    def there(said: str, rule: bool) -> bool:
        return any(k.id not in late and (not rule or k.labels.get("kind") == "rule") 
                   for k in topics.standing(workspace, said))
    for name, b, note, labels, wanted in new:
        try:
            if there(topics.words(note), "rule" in (labels.get("kind"), b.fields.get("kind"))):
                topics.drop_notes(workspace, name, [b])
                continue
            late.discard(b.id)
            if labels or wanted:
                topics.change_note(workspace, name, b, topics.set_labels(note, labels))
        except topics.Changed:
            continue                       # edited this moment; the next record sees it
        if wanted and (why := replace_old(workspace, name, b.id, wanted)):
            logger.info("memory record (%s): %s", name, why)
    if topics.TRAY in names:
        try:
            topic_rules.tray_to_always(workspace)
        except topics.ReadOnly:
            logger.warning("memory record: a rule stays in the tray; user_directives.md cannot be written")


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
                   coming=(), kept: set[str] | None = None) -> tuple[str, int, list[str]]:
    """The notes of one add block into the topic the agent named: ``(the topic
    or the tray, how many, remarks)``. A topic that does not exist is made with
    its first note when the block says ``when`` to look there; without that the
    notes go to the tray. A note whose words the project already has is not
    added again. A rule has to be in the user's words, else it is an ordinary
    note; one that has no topic to go to is added to ``always`` for
    ``add_rules``. ``coming``: the folder names of the topics the whole reply
    makes, which an ``also:`` may name. ``kept`` gets the words of the notes
    not added because the project has them."""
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
            if labels.get("kind") != "rule" and topics.standing(workspace, topics.words(note)):
                if kept is not None:
                    kept.add(topics.words(note))
                continue
            stamp = topics.make_note(note[0][len(b.prefix):], note[1:], by=agent,
                                     session=session_id or "", **labels)
            ids = topics.add_notes(workspace, name, [stamp], attrib=attrib, today=today,
                                   title=said_name.replace("-", " "), when=when)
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
