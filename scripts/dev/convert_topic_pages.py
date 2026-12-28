#!/usr/bin/env python3
# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Turn the one-file topics of a development build into topic folders.

    python scripts/dev/convert_topic_pages.py <project folder>

No release ever wrote such files, so the app does not convert them and does
not import this script. Quit Orbital first, and run this before a build with
topic folders opens the project. Everything it changes is copied to
``orbital/backups/before-folders-<time>/`` before. All folders are written and
checked before the first old file is removed; on any trouble until then, what
was written is taken away again and nothing has changed. After trouble while
the old files are removed, run it again: it goes on where it stopped.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agent_os.agent import state_blocks, topic_move, topic_tidy, topics  # noqa: E402

_LINKS_RE = re.compile(r"\n*^<!--links:start\b.*?^<!--links:end-->[ \t]*$", re.DOTALL | re.MULTILINE)
_OLD_MOVED_LINE = "The notes of this file are in the topic files now; `orbital/INDEX.md` says which."


class Stop(RuntimeError):
    """Nothing was changed."""


def _old_pages(workspace: str) -> tuple[list[topics.Page], list[str]]:
    """The pages, and the paths of the group files."""
    folder = topics.topics_dir(workspace)
    names = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    pages = []
    for n in names:
        path = os.path.join(folder, n)
        if n.endswith(".md") and n[0] not in "_." and os.path.isfile(path):
            page = topics.parse_page(topics._read_bytes(path), n[:-3], path)
            if page.fields.get("format") != "1" or not page.writable or not topics.valid_name(page.name):
                raise Stop(f"{path} is not a topic page this script can convert")
            pages.append(page)
    return pages, [os.path.join(folder, n) for n in names if n.startswith("_group-") and n.endswith(".md")]


def _own_text(page: topics.Page) -> str:
    """What a person wrote on the page outside the notes; headings between
    notes have nothing left to stand over."""
    body = topics.remove_notes(_LINKS_RE.sub("", "\n" + page.body), set(map(topics.key, page.notes)))
    return "\n".join(ln for ln in body.split("\n") if ln.strip() and not state_blocks.heading_level(ln))


def _missing(workspace: str, page: topics.Page) -> list[str]:
    """What of the page is not in its folder."""
    now = topics.read_page(workspace, page.name)
    have = set(map(topics.key, now.notes))
    said = {topics.words(b) for b in now.notes}
    text = _own_text(page)
    return [b.id or topics.words(b)[:60] for b in page.notes
            if topics.key(b) not in have and (b.id or topics.words(b) not in said)] \
        + ([text[:60]] if text not in now.body else [])


def _back_up(workspace: str, more: list[str]) -> str:
    root = topics.orbital_dir(workspace)
    target = os.path.join(root, "backups", "before-folders-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    shutil.copytree(topics.topics_dir(workspace), os.path.join(target, "topics"))
    for path in (topics.index_path(workspace), *more):
        if os.path.isfile(path):
            shutil.copy2(path, target)
    return target


def _write(workspace: str, pages: list[topics.Page]) -> None:
    for page in pages:
        topics.add_notes(workspace, page.name, [b.lines for b in page.notes], title=page.title, when=page.when)
        now = topics.read_page(workspace, page.name)
        if text := _own_text(page):
            topics._replace(now.path, now.raw, now.text.rstrip("\n") + "\n\n" + text)
        if missing := _missing(workspace, page):
            raise Stop(f"not all of {page.name} arrived: {missing[:5]}")


def convert(workspace: str) -> tuple[int, int, str]:
    """``(topics, notes, the backup)``. Raises ``Stop``."""
    with topics.lock(workspace):
        pages, groups = _old_pages(workspace)
        there = topics.topic_names(workspace)
        todo = [p for p in pages if p.name not in there or _missing(workspace, p)]
        if clash := [p.name for p in todo if p.name in there]:
            raise Stop(f"there are topic folders already that do not hold the notes of their page: {', '.join(clash)}")
        # The sentence an emptied old file holds has other words now; the app
        # would take the old one for a note.
        emptied = [p for p in (os.path.join(topics.orbital_dir(workspace), f) for f in (*topic_move.LIVE, *topic_move.ARCHIVES))
                   if _OLD_MOVED_LINE.encode() in (topics._read_bytes(p) or b"")]
        if not pages and not groups and not emptied:
            raise Stop("there are no topic pages in the one-file form")
        backup = _back_up(workspace, emptied)
        state = topics.read_state(workspace)
        with topics.journal() as did:
            try:
                _write(workspace, todo)
            except BaseException:
                topic_tidy._put_back(workspace, list(did.steps), state)
                raise
        for page in pages:
            topics._remove(page.path, page.raw)
        for path in groups:
            os.remove(path)
        for path in emptied:
            raw = topics._read_bytes(path)
            topics._replace_bytes(path, raw, raw.replace(_OLD_MOVED_LINE.encode(), topic_move.MOVED_LINE.encode()))
        topics.update_state(workspace, format=topics.FORMAT)
        topics.reconcile(workspace)
        return len(pages), sum(len(p.notes) for p in pages), backup


def main(argv: list[str]) -> int:
    if len(argv) != 2 or not os.path.isdir(argv[1]):
        print("usage: convert_topic_pages.py <project folder>", file=sys.stderr)
        return 2
    try:
        n, notes, backup = convert(os.path.abspath(argv[1]))
    except Stop as e:
        print(f"Nothing changed: {e}.", file=sys.stderr)
        return 1
    print(f"{notes} notes of {n} topics are in folders now. The files from before are in {backup}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
