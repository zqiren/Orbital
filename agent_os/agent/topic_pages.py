# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Turns the one-file topics of a development build into topic folders.

Builds between v0.29.0 and topic folders kept a topic as one page,
``topics/<name>.md`` with ``format: 1``. ``convert`` is the first step of
``topic_move.settle``, so it runs at a project's first use, under the same
lock and after the same backup as the change from the released layout. No
model. A page is removed only when its folder holds everything it said; after
a stop at any point the next run goes on, and adds nothing twice.
"""

from __future__ import annotations

import os
import re

from agent_os.agent import state_blocks, topic_move, topics

_LINKS_RE = re.compile(r"\n*^<!--links:start\b.*?^<!--links:end-->[ \t]*$", re.DOTALL | re.MULTILINE)
_OLD_MOVED_LINE = b"The notes of this file are in the topic files now; `orbital/INDEX.md` says which."


def _is_page(path: str, old_project: bool) -> bool:
    """In a project of such a build every loose file is a topic, also one an
    agent wrote without a header."""
    page = topics._read_file(path)
    return page.writable and topics._is_topic_name(page.name) \
        and page.fields.get("format", "1" if old_project else "") == "1"


def _own_text(page: topics.Page) -> str:
    """What a person wrote on the page outside the notes; headings between
    notes have nothing left to stand over."""
    body = topics.remove_notes(_LINKS_RE.sub("", "\n" + page.body), set(map(topics.key, page.notes)))
    return "\n".join(ln for ln in body.split("\n") if ln.strip() and not state_blocks.heading_level(ln))


def _missing(workspace: str, page: topics.Page) -> list[state_blocks.Block]:
    """The notes of the page that are not in its folder. One without an id, or
    whose id another note there has, got a new id and is known by its words."""
    now = topics.read_page(workspace, page.name).notes
    have, ids = set(map(topics.key, now)), {b.id for b in now}
    said = {(topics.words(b), topics.protection(b)) for b in now}
    return [b for b in page.notes if topics.key(b) not in have and not (
        (not b.id or b.id in ids) and (topics.words(b), topics.protection(b)) in said)]


def _to_folder(workspace: str, path: str) -> None:
    page = topics._read_file(path)
    topics.add_notes(workspace, page.name, [b.lines for b in _missing(workspace, page)],
                     title=page.title, when=page.when, fresh=False)      # they count as compared
    top = topics.read_page(workspace, page.name)
    if (text := _own_text(page)) not in top.body:
        topics._replace(top.path, top.raw, top.text.rstrip("\n") + "\n\n" + text)
    if left := _missing(workspace, page):
        raise topic_move.MoveFailed(f"{len(left)} notes of {path} did not arrive")
    topics._remove(path, page.raw)


def convert(workspace: str) -> None:
    """Called with ``topics.lock`` held. Raises when it could not finish."""
    folder = topics.topics_dir(workspace)
    state = topics.read_state(workspace)
    old_project = state.get("format") == 1
    loose = [os.path.join(folder, n) for n in sorted(os.listdir(folder)) if n.endswith(".md")] \
        if os.path.isdir(folder) else []
    pages = [p for p in loose if _is_page(p, old_project)]
    if not old_project and not pages:
        return
    # Kept from the first try on: a later copy would hold a project half changed.
    backup = state.get("converting") or topic_move.back_up(workspace)
    topics.update_state(workspace, converting=backup)
    for f in (*topic_move.LIVE, *topic_move.ARCHIVES):
        # The sentence an emptied old file holds has other words now.
        path = os.path.join(topics.orbital_dir(workspace), f)
        raw = topics._read_bytes(path) or b""
        if _OLD_MOVED_LINE in raw:
            topics._replace_bytes(path, raw, raw.replace(_OLD_MOVED_LINE, topic_move.MOVED_LINE.encode()))
    for path in loose:                         # the lists of grouped topics: Orbital built them
        if os.path.basename(path).startswith("_group-"):
            topics._remove(path, topics._read_bytes(path))
    for path in pages:
        topics._retry(lambda: _to_folder(workspace, path))
    # ``told`` False: the chat says once more that there is a copy.
    topics.update_state(workspace, format=topics.FORMAT, backup=backup, told=False, converting=None)
