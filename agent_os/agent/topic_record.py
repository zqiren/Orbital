# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The end-of-round record in a project with topic pages.

The recording agent picks an existing topic or the tray for each new note; it
never makes a topic. Three ways in, one grammar: the reply form
(``record_reply``), the agent's own file tools, and Orbital's own agent, which
uses the reply form. A note is a bullet with indented label lines::

    - Never tag before CI is green: the tag builds what is there.
      kind: lesson
      before: tagging a release
      also: running-tests
      replaces: - Tag first, CI later.

``fold`` turns the label lines into the note's hidden line. They count only in
a note that has a ``kind:`` line, so a person's own "before: lunch" stays text.
"""

from __future__ import annotations

import logging
import os
import re

from agent_os.agent import memory_entries, state_blocks, topic_rules, topics
from agent_os.agent.project_paths import ProjectPaths
from agent_os.utils.text_io import read_text_lenient

logger = logging.getLogger(__name__)

#: A new note longer than this is sent back once to be shortened or split.
NOTE_TOKENS = 400
#: The newest notes quoted in the record message, so one can be replaced.
NEWEST_NOTES = 9

_LABEL_RE = re.compile(
    r"^\s+(?:- )?(kind|before|also|replaces|supersedes|unconfirmed)\s*[:：]\s*(\S.*?)\s*$", re.I)
_QUOTES = " \"'“”「」"
_RULE_RE = re.compile(r"<rule(?:\s+covers\s*=\s*([\"'])([^\n]*?)\1)?\s*>(.*?)</rule\s*>", re.S | re.I)


# --- the message -----------------------------------------------------------

_NOTE_RULES = (
    "What is worth a note: without it a later agent would do something wrong or redo\n"
    "work, and could not find it out from the project's own files. One note is one\n"
    "`- ` line that holds one fact with its reason and stands on its own; at most\n"
    "three short sentences, detail on indented lines under it only when needed. It\n"
    "belongs in the topic whose line below names the moment a later agent will need\n"
    "it. If none fits, put it in orbital/topics/_tray.md. Never make a new topic file\n"
    "and never sort or reword other notes. Status goes in PROJECT_STATE.md, not in a note.\n"
    "Under the note, these indented lines (leave out the ones that do not apply):\n"
    "  kind: lesson | decision | fact | file | rule (only what 3 below describes)\n"
    "  before: <only if doing an action does harm: that action, in a few words, as in\n"
    "    \"tagging a release\". It puts the note at the top of its page. Most notes, and\n"
    "    decisions, have none>\n"
    "  also: <the name of a second topic that needs it too>\n"
    "  replaces: <the first line of an older note that this one makes wrong, word for\n"
    "    word. Only a note you saw in this conversation or below>\n"
    "  unconfirmed: yes   <if you inferred it and nobody confirmed it>\n"
)

_RULE_RULES = (
    "Did the user state a standing rule for this project in this conversation? Record it\n"
    "in the user's own words, copied exactly. Not a one-time wish (\"don't deploy today\"\n"
    "is status, with its end date), not your own lesson, and nothing you are unsure is a\n"
    "rule. Ask of it: does it apply to any task?\n"
    "- Yes: {always}\n"
    "- Only to one kind of work, and a topic's line below names that work: a note in that\n"
    "  topic with `kind: rule` that holds the user's words and nothing else. It leads the page.\n"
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
    "2. Was something learned that a later agent would need? Add a note.\n"
    + _NOTE_RULES.replace("{", "{{").replace("}", "}}")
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
    "<add path=\"orbital/topics/<an existing topic, or _tray>.md\">\n"
    "- <the note>\n"
    "  kind: lesson\n"
    "  before: <the action it warns about>\n"
    "</add>\n"
    "<rule covers=\"<what it is about>\"><the user's words></rule>\n"
    "{notes_form}"
    "</orbit-record>\n"
    "{nothing}"
    "{topics}{newest}{key_headings}"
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
    "2. Was something learned that a later agent would need? Add a note at the top of\n"
    "the notes of the topic file it belongs to (create only orbital/topics/_tray.md if\n"
    "it is missing; it needs no header).\n"
    + _NOTE_RULES.replace("{", "{{").replace("}", "}}")
    + "3. " + _RULE_RULES.replace("{always}", _ALWAYS_TOOLS) +
    "A line in orbital/INDEX.md, above its topics part, is only for a file or folder\n"
    "many topics need. Never edit between its topics markers: Orbital builds that.\n"
    "Never write the hidden <!--mem--> lines; Orbital adds them. Edit only the files\n"
    "named here, write only what you already know, then stop without further reply.\n"
    "If nothing durable happened, reply exactly: nothing to record\n"
    "{topics}{newest}"
)


def _topic_list(workspace: str) -> str:
    rows = [f"orbital/topics/{p.name}.md: {p.when}" for p in topics.pages(workspace) if p.writable]
    return ("--- topics (file: when it is needed) ---\n" + "\n".join(rows or ["none yet: use the tray"])
            + "\n")


def _newest_notes(workspace: str) -> str:
    rows = []
    for name in (*topics.topic_names(workspace), topics.TRAY):
        for b in topics.read_page(workspace, name).notes:
            rows.append(((b.fields.get("touched") or b.created or "", -b.start), name, b))
    rows.sort(key=lambda r: r[0], reverse=True)
    if not rows:
        return ""
    return ("--- newest notes (first lines) ---\n"
            + "\n".join(f"{b.content_lines[0]}   ({name})" for _k, name, b in rows[:NEWEST_NOTES])
            + "\n")


def _absolute(text: str, memory_dir: str | None) -> str:
    if not memory_dir:
        return text
    base = memory_dir.rstrip("/\\").replace("\\", "/") + "/"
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
        topics=slot % "topics",
        key_headings="--- headings in orbital/INDEX.md ---\n" + "\n".join(heads) + "\n" if heads else "",
        **{k: slot % k for k in ("boundary", "extra", "index", "newest", "state", "notes")})
    text = _absolute(text, memory_dir)
    index_name = _absolute("orbital/INDEX.md", memory_dir)
    fills = {
        "boundary": boundary.rstrip("\n") + "\n" if boundary else "",
        "extra": extra.rstrip("\n") + "\n" if extra else "",
        "index": loop.render_index_notes(index_notes, index_name),
        "topics": _absolute(_topic_list(workspace), memory_dir),
        "newest": _newest_notes(workspace),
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
        boundary="\x00boundary\x00", index="\x00index\x00", topics="\x00topics\x00",
        newest="\x00newest\x00")
    text = _absolute(text, memory_dir)
    fills = {
        "boundary": boundary.rstrip("\n") + "\n" if boundary else "",
        "index": loop.render_index_notes(index_notes, _absolute("orbital/INDEX.md", memory_dir)),
        "topics": _absolute(_topic_list(workspace), memory_dir),
        "newest": _newest_notes(workspace),
    }
    return re.sub("\x00(\\w+)\x00", lambda m: fills[m.group(1)], text)


# --- the grammar -----------------------------------------------------------

def fold(workspace: str, note: list[str]) -> tuple[list[str], dict[str, str], str]:
    """``(the note without its label lines, the labels, the line or id it
    replaces)``. Unchanged when it has no ``kind:`` line."""
    found = [(i, m.group(1).lower(), m.group(2)) for i, ln in enumerate(note)
             if i and (m := _LABEL_RE.match(ln))]
    if not any(k == "kind" for _i, k, _v in found):
        return note, {}, ""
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
            names = [n for x in re.split(r"[,，\s]+", v)
                     if (n := topics.find_topic(workspace, x)) and n != topics.TRAY]
            if names:
                labels[k] = ",".join(dict.fromkeys(names))
        elif k == "unconfirmed":
            if v.lower() not in ("no", "false", "否"):
                labels[k] = "yes"
        else:
            replaces = v
        gone.add(i)
    return [ln for i, ln in enumerate(note) if i not in gone], labels, replaces


def _find_replaced(workspace: str, wanted: str, own: set[str]) -> tuple[str, str] | None:
    """``(where, id)`` of the one note whose first line or id is ``wanted``."""
    from agent_os.agent import topic_move
    key = memory_entries._quote_key(re.sub(r"\s+\([\w-]+\)$", "", wanted))
    ident = wanted.strip().removeprefix("id:")
    hits = []
    for name in (*topics.topic_names(workspace), topics.TRAY):
        hits += [(name, b) for b in topics.read_page(workspace, name).notes]
    for f in topics._OLD_FILES:
        hits += [(f, b) for b in topic_move.old_notes(workspace, f)]
    hits = [(w, b.id) for w, b in hits if b.id and b.id not in own
            and (b.id == ident or memory_entries._bullet_key(b) in (key, memory_entries._quote_key(wanted)))]
    return hits[0] if len(hits) == 1 else None


def replace_old(workspace: str, page: str, new_id: str, wanted: str, attrib: dict | None = None) -> str:
    """Send the note ``wanted`` names to history, replaced by ``new_id`` on
    ``page``. "" when done, else why nothing moved."""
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
            return f"the page of id:{old} is read-only; nothing was replaced"
        target = topics.read_page(workspace, page)
        b = next((b for b in target.notes if b.id == new_id), None)
        if b is not None and target.writable:
            ids = list(dict.fromkeys([*topics.split_ids(b.fields.get("replaces")), old]))
            topics.write_page(target, topics.replace_note(
                target.body, b, topics.set_labels(b.lines, {"replaces": ",".join(ids)})),
                attrib=attrib)
    return ""


def absorb(workspace: str) -> None:
    """After agents wrote pages with their own tools: label lines become the
    hidden line, and a note that says what it replaces does so."""
    with topics.lock(workspace):
        for name in (*topics.topic_names(workspace), topics.TRAY):
            topics.stamp_page(workspace, name)
            page = topics.read_page(workspace, name)
            if not page.writable:
                continue
            for b in page.notes:
                if b.fields.get("kind"):
                    continue               # labelled already: its lines are its words
                lines, labels, wanted = fold(workspace, b.lines)
                if not labels and not wanted:
                    continue
                now = topics.read_page(workspace, name)
                try:
                    topics.write_page(now, topics.replace_note(
                        now.body, b, topics.set_labels(lines, labels)))
                except topics.Changed:
                    continue               # edited this moment; the next record sees it
                if wanted and (why := replace_old(workspace, name, b.id, wanted)):
                    logger.info("memory record (%s): %s", name, why)
            try:
                topic_rules.lead(workspace, name)
            except topics.Changed:
                continue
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


def add_from_reply(workspace: str, name: str, lines: list[str], *, agent: str,
                   session_id: str | None, attrib: dict, today: str | None = None,
                   user_texts=(), always: list[tuple[str, str]] | None = None) -> tuple[int, list[str]]:
    """The notes of one add block into topic ``name``: ``(how many, remarks)``.
    A note whose words the project already has is not added again. A rule has
    to be in the user's words, else it is an ordinary note; one that has no
    topic page to go to is added to ``always`` for ``add_rules``."""
    heard = [topic_rules.plain(t) for t in user_texts]
    always = [] if always is None else always
    said: list[str] = []
    _body, _all, blocks = topics._notes_in("\n".join(_as_notes(lines)))
    added = 0
    with topics.lock(workspace):
        if name != topics.TRAY and not topics.read_page(workspace, name).writable:
            said.append(f"{name}.md is read-only for this version; the note went to the tray")
            name = topics.TRAY
        have = {topics.words(b) for n in (*topics.topic_names(workspace), topics.TRAY)
                for b in topics.read_page(workspace, n).notes}
        for b in blocks:
            note, labels, wanted = fold(workspace, b.content_lines)
            labels = {k: v for k, v in labels.items() if not (k == "also" and v == name)}
            if labels.get("kind") == "rule":
                words = topics.words(note).strip(_QUOTES)
                if not any(topic_rules.plain(words) in t for t in heard):
                    said.append(f'"{words[:120]}" is not in the user\'s messages; kept as a note, not as a rule')
                    del labels["kind"]
                elif name == topics.TRAY or not topics.read_page(workspace, name).raw:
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
            try:
                ids = topics.add_notes(workspace, name, [stamp], attrib=attrib, today=today)
            except FileNotFoundError:
                if labels.get("kind") == "rule":
                    always.append((topics.words(note), ""))
                    continue
                # Deleted or emptied by the user, or caught empty while another
                # program saves it: one page never costs the whole record.
                said.append(f"{name}.md is missing or empty; the note went to the tray")
                name = topics.TRAY
                ids = topics.add_notes(workspace, name, [stamp], attrib=attrib, today=today)
            have.add(topics.words(note))
            added += 1
            if wanted and (why := replace_old(workspace, name, ids[0], wanted, attrib)):
                said.append(why)
    return added, said


def _as_notes(lines: list[str]) -> list[str]:
    """Plain paragraphs in an add block become notes; headings are dropped
    (a page has none)."""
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
