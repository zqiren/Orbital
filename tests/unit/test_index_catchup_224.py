# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 224 B3: INDEX upkeep gets a second chance.

- A place offered once is named again when files were CREATED in it this
  turn and INDEX still has no line for it (a modified file does not).
- A record message naming fewer than ``INDEX_PLACES_PER_TURN`` places fills
  the rest with never-offered top-level entries INDEX has no line for, most
  recently changed first; they are marked offered when the message is sent.
- The catch-up (memory pass and the fill) skips what git ignores and ranks
  by recency, not by name.
- The offered list written under the old rule is cleared once per project,
  behind a key in the same marker file; every other key is kept.
"""

from __future__ import annotations

import json
import os
import time

import pytest

from agent_os.agent import memory_editor as E
from agent_os.agent import memory_entries as M
from agent_os.agent.loop import build_worker_memory_record_text, render_index_notes


def _touch(root, rel, text="x", age=None):
    path = os.path.join(str(root), *rel.rstrip("/").split("/"))
    if rel.endswith("/"):
        os.makedirs(path, exist_ok=True)
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    if age is not None:
        t = time.time() - age
        os.utime(path, (t, t))
    return path


def _orb(ws):
    return os.path.join(str(ws), "orbital")


INDEX = "# INDEX\n- `docs/` — design notes\n"


def _project(tmp_path):
    ws = tmp_path / "ws"
    _touch(ws, "orbital/INDEX.md", INDEX)
    _touch(ws, "docs/a.md")
    return ws


# ---------------------------------------------------------------------------
# Re-offer on creation
# ---------------------------------------------------------------------------


def test_an_offered_place_is_named_again_when_files_are_created_in_it(tmp_path):
    ws = _project(tmp_path)
    _touch(ws, "reports/q4/new.md")
    _touch(ws, "reports/old.md")
    E.mark_offered(_orb(ws), ["reports/"])
    created = E.index_notes(str(ws), ["reports/q4/new.md"], created=["reports/q4/new.md"])
    assert created.turn_places == ["reports/"]
    modified = E.index_notes(str(ws), ["reports/old.md"])
    assert modified.turn_places == []


def test_a_listed_place_is_never_named_however_many_files_appear(tmp_path):
    ws = _project(tmp_path)
    _touch(ws, "docs/new.md")
    notes = E.index_notes(str(ws), ["docs/new.md"], created=["docs/new.md"])
    assert notes.turn_places == []


# ---------------------------------------------------------------------------
# The fill: never-offered top-level entries, most recently changed first
# ---------------------------------------------------------------------------


def _catchup_project(tmp_path):
    ws = _project(tmp_path)
    _touch(ws, ".gitignore", "build/\n*.egg-info/\n")
    _touch(ws, "old/a.md", age=86400 * 30)
    _touch(ws, "old/", age=86400 * 30)
    _touch(ws, "mid/deep/b.md", age=86400 * 2)
    _touch(ws, "mid/", age=86400 * 40)          # the folder's own mtime is old
    _touch(ws, "mid/deep/", age=86400 * 40)
    _touch(ws, "fresh/c.md", age=60)
    _touch(ws, "build/out.js")                   # git-ignored
    _touch(ws, "pkg.egg-info/PKG-INFO")          # git-ignored
    _touch(ws, "node_modules/x/i.js")            # never offered
    _touch(ws, "empty/")                         # nothing tracked in it
    _touch(ws, "README.md", age=86400 * 10)
    return ws


def test_catch_up_skips_what_git_ignores_and_ranks_by_recency(tmp_path):
    ws = _catchup_project(tmp_path)
    assert E.catchup_places(str(ws)) == ["fresh/", "mid/", "README.md", "old/"]


def test_the_record_message_fills_its_free_slots_with_catch_up(tmp_path):
    ws = _catchup_project(tmp_path)
    _touch(ws, "reports/r.md")
    notes = E.index_notes(str(ws), ["reports/r.md"], created=["reports/r.md"])
    assert notes.turn_places == ["reports/"]
    assert notes.catchup == ["fresh/", "mid/", "README.md", "old/"]
    assert notes.places == ["reports/", "fresh/", "mid/", "README.md", "old/"]
    E.mark_offered(_orb(ws), notes.places)
    again = E.index_notes(str(ws), [])
    assert again.places == [] and not again


def test_the_fill_never_exceeds_the_per_turn_limit(tmp_path, monkeypatch):
    ws = _catchup_project(tmp_path)
    for name in ("p1", "p2", "p3", "p4", "p5", "p6"):
        _touch(ws, f"{name}/f.md")
    notes = E.index_notes(str(ws), [f"p{i}/f.md" for i in range(1, 7)])
    assert notes.turn_places == ["p1/", "p2/", "p3/", "p4/", "p5/"]
    assert notes.catchup == []
    monkeypatch.setattr(E, "INDEX_PLACES_PER_TURN", 2)
    notes = E.index_notes(str(ws), [])
    assert len(notes.places) == 2


def test_no_index_means_no_fill(tmp_path):
    ws = tmp_path / "ws"
    _touch(ws, "fresh/c.md")
    assert not E.index_notes(str(ws), [])


def test_the_fill_is_rendered_as_its_own_sentence():
    both = E.IndexNotes(places=["reports/", "fresh/", "old/"], fill_from=1)
    text = render_index_notes(both)
    assert ("The changed files live in places orbital/INDEX.md has no line for: reports/.\n"
            "orbital/INDEX.md also has no line for: fresh/, old/.\n"
            "Give one a line only if it belongs under the INDEX rule in this message;\n"
            "skipping is a valid answer.\n") == text
    only = E.IndexNotes(places=["fresh/"], fill_from=0)
    assert render_index_notes(only) == (
        "These places in the project have no line in orbital/INDEX.md: fresh/.\n"
        "Give one a line only if it belongs under the INDEX rule in this message;\n"
        "skipping is a valid answer.\n")
    worktree = build_worker_memory_record_text([], memory_dir="/proj/orbital", index_notes=only)
    assert "have no line in /proj/orbital/INDEX.md: fresh/.\n" in worktree


def test_the_memory_pass_gate_does_not_rank(tmp_path, monkeypatch):
    ws = _catchup_project(tmp_path)
    calls = []
    monkeypatch.setattr(E, "_newest_mtime", lambda *a, **k: calls.append(a) or 0.0)
    assert set(E.catchup_places(str(ws), rank=False)) == {"fresh/", "mid/", "README.md", "old/"}
    assert calls == []


def test_catch_up_without_a_listing_keeps_the_old_order(tmp_path, monkeypatch):
    from agent_os.history import rules

    def no_rg(*_a, **_k):
        raise rules.ListingUnavailable("ripgrep not found")

    monkeypatch.setattr(rules, "list_tracked", no_rg)
    ws = _catchup_project(tmp_path)
    got = E.catchup_places(str(ws))
    assert set(got) >= {"fresh/", "mid/", "old/", "pkg.egg-info/", "README.md"}


def test_catch_up_prefers_the_watchers_listing(tmp_path, monkeypatch):
    ws = _catchup_project(tmp_path)

    class _Hist:
        def tracked_files(self, workspace):
            return ["old/a.md", "README.md"]

    monkeypatch.setattr(E, "_active_history", lambda: _Hist())
    assert E.catchup_places(str(ws)) == ["README.md", "old/"]


# ---------------------------------------------------------------------------
# The one-time reset of the old offered list
# ---------------------------------------------------------------------------


def _write_marker(orb, data):
    os.makedirs(orb, exist_ok=True)
    with open(os.path.join(orb, ".memory_cleanup.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh)


def test_a_list_written_under_the_old_rule_reads_as_empty_and_is_replaced(tmp_path):
    orb = _orb(tmp_path)
    old = {"state_size": 10, "editor_last_run": "2026-12-01T00:00:00+00:00",
           "editor_last_outcome": "no_change", "index_offered": ["docs/", "evidence/"],
           "future_key": [1]}
    _write_marker(orb, old)
    assert E.offered_places(orb) == []
    assert E.read_marker(orb) == old                      # reading writes nothing
    E.mark_offered(orb, ["src/"])
    data = E.read_marker(orb)
    assert data["index_offered"] == ["src/"]
    assert data[E.INDEX_OFFERED_RESET_KEY] == E.INDEX_OFFERED_RESET_VALUE
    for key in ("state_size", "editor_last_run", "editor_last_outcome", "future_key"):
        assert data[key] == old[key]
    assert E.offered_places(orb) == ["src/"]
    E.mark_offered(orb, ["lib/"])
    assert E.offered_places(orb) == ["src/", "lib/"]      # reset happens once


def test_a_pass_marker_write_keeps_the_reset_and_the_list(tmp_path):
    orb = _orb(tmp_path)
    _touch(tmp_path, "orbital/PROJECT_STATE.md")
    E.mark_offered(orb, ["src/"])
    E.write_marker(orb, editor_ran_at=None)
    assert E.offered_places(orb) == ["src/"]


def test_the_reset_key_alone_does_not_read_as_a_past_pass(tmp_path):
    orb = _orb(tmp_path)
    _touch(tmp_path, "orbital/PROJECT_STATE.md")
    E.mark_offered(orb, ["src/"])
    assert E.watermark(orb) is None and E.has_delta(orb) is True


def test_a_fresh_project_starts_under_the_new_rule(tmp_path):
    orb = _orb(tmp_path)
    E.mark_offered(orb, ["a/"])
    assert E.offered_places(orb) == ["a/"]
    assert E.read_marker(orb)[E.INDEX_OFFERED_RESET_KEY] == E.INDEX_OFFERED_RESET_VALUE
