# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 154 §5.1 — the daemon-side checked state (``checked.json``)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from agent_os.daemon_v2.checked_store import CheckedStore, session_key

NOW = datetime(2026, 11, 4, 12, 0, 0, tzinfo=timezone.utc)
RECENT = "2026-11-03T10:00:00+00:00"
LATER = "2026-11-04T09:00:00+00:00"
OLD = "2026-10-01T10:00:00+00:00"  # outside the 14-day window


def _store(tmp_path):
    return CheckedStore.in_dir(str(tmp_path), now_fn=lambda: NOW)


def test_session_key_prefers_uuid():
    assert session_key({"session_id": "sess_1", "session_uuid": "u1"}) == "u1"
    assert session_key({"session_id": "u2"}) == "u2"
    assert session_key({}) is None


def test_seed_once_marks_existing_replies_checked(tmp_path):
    st = _store(tmp_path)
    rows = [
        {"session_id": "a", "last_reply_at": RECENT},
        {"session_id": "b", "last_reply_at": None},
        {"session_id": "c", "last_reply_at": OLD},  # outside the window: not kept
    ]
    assert st.seed_if_absent("p", rows) == {"a": RECENT}
    # Second seed with a newer reply never overwrites: seeding runs once.
    assert st.seed_if_absent("p", [{"session_id": "a", "last_reply_at": LATER}]) == {"a": RECENT}
    on_disk = json.loads((tmp_path / "checked.json").read_text())
    assert on_disk == {"p": {"a": RECENT}}


def test_empty_project_seeds_to_present_empty_map(tmp_path):
    st = _store(tmp_path)
    assert st.project("p") is None
    st.seed_if_absent("p", [])
    assert st.project("p") == {}
    # A reply landing later is unchecked (no re-seed).
    rows = st.annotate("p", [{"session_id": "a", "last_reply_at": LATER}])
    assert rows[0]["checked_reply_at"] is None


def test_mark_keeps_the_later_time(tmp_path):
    st = _store(tmp_path)
    st.seed_if_absent("p", [])
    assert st.mark("p", "a", LATER) is True
    assert st.mark("p", "a", RECENT) is False  # an older check never moves it back
    assert st.project("p") == {"a": LATER}
    assert st.mark("p", "a", LATER) is False


def test_mark_drops_entries_older_than_the_window(tmp_path):
    (tmp_path / "checked.json").write_text(json.dumps({"p": {"old": OLD, "a": RECENT}}))
    st = _store(tmp_path)
    st.mark("p", "b", LATER)
    assert st.project("p") == {"a": RECENT, "b": LATER}


def test_mark_rejects_a_non_time(tmp_path):
    st = _store(tmp_path)
    with pytest.raises(ValueError):
        st.mark("p", "a", "yesterday")


def test_annotate_adds_checked_reply_at(tmp_path):
    st = _store(tmp_path)
    rows = [{"session_id": "a", "session_uuid": "ua", "last_reply_at": RECENT}]
    st.annotate("p", rows)
    assert rows[0]["checked_reply_at"] == RECENT
    rows2 = [{"session_id": "a", "session_uuid": "ua", "last_reply_at": LATER},
             {"session_id": "n", "last_reply_at": LATER}]
    st.annotate("p", rows2)
    assert rows2[0]["checked_reply_at"] == RECENT  # the newer reply is unchecked
    assert rows2[1]["checked_reply_at"] is None


def test_corrupt_file_reads_as_absent_and_is_replaced(tmp_path):
    (tmp_path / "checked.json").write_text("{not json")
    st = _store(tmp_path)
    assert st.project("p") is None
    st.seed_if_absent("p", [{"session_id": "a", "last_reply_at": RECENT}])
    assert json.loads((tmp_path / "checked.json").read_text()) == {"p": {"a": RECENT}}


def test_reload_from_disk(tmp_path):
    _store(tmp_path).seed_if_absent("p", [{"session_id": "a", "last_reply_at": RECENT}])
    assert _store(tmp_path).project("p") == {"a": RECENT}


@pytest.mark.parametrize("live", [
    {"status": "running"}, {"status": "waiting"}, {"status": "queued"},
    {"status": "idle", "worker_running": True},
])
def test_seed_skips_a_session_that_is_live_at_seed_time(tmp_path, live):
    """Smoke 2026-11-04: the first read of a project landed while a turn was
    still in its end-of-run record step — the reply already written, the
    session still running — and the seed swallowed that fresh reply, so the
    finished task never reached the Workbench. A live session's reply is the
    one being produced now, not history: it stays unchecked."""
    st = _store(tmp_path)
    rows = [{"session_id": "hist", "status": "idle", "last_reply_at": RECENT},
            {"session_id": "live", "last_reply_at": LATER, **live}]
    assert st.seed_if_absent("p", rows) == {"hist": RECENT}
    annotated = st.annotate("p", [dict(r, status="idle", worker_running=False) for r in rows])
    assert [r["checked_reply_at"] for r in annotated] == [RECENT, None]


# -- #207: mark as unread ----------------------------------------------------


def test_mark_unread_is_a_flag_annotated_on_the_row(tmp_path):
    st = _store(tmp_path)
    st.seed_if_absent("p", [{"session_id": "a", "last_reply_at": RECENT}])
    assert st.mark_unread("p", "a") is True
    assert st.mark_unread("p", "a") is False  # already marked
    rows = st.annotate("p", [{"session_id": "a", "last_reply_at": RECENT},
                             {"session_id": "b", "last_reply_at": RECENT}])
    assert [r["marked_unread"] for r in rows] == [True, False]
    # Not a rewind: the checked time is untouched.
    assert rows[0]["checked_reply_at"] == RECENT


def test_mark_unread_works_without_a_reply_and_outside_the_window(tmp_path):
    st = _store(tmp_path)
    st.seed_if_absent("p", [])
    st.mark_unread("p", "never_answered")
    st.mark_unread("p", "old")
    rows = st.annotate("p", [{"session_id": "never_answered", "last_reply_at": None},
                             {"session_id": "old", "last_reply_at": OLD}])
    assert [r["marked_unread"] for r in rows] == [True, True]
    # A later write that prunes old checked times keeps the flag.
    st.mark("p", "x", LATER)
    assert _store(tmp_path).marked("p") == {"never_answered", "old"}


def test_a_check_clears_the_flag(tmp_path):
    st = _store(tmp_path)
    st.seed_if_absent("p", [{"session_id": "a", "last_reply_at": RECENT}])
    st.mark_unread("p", "a")
    # The same reply checked again: the time does not move, the flag clears.
    assert st.mark("p", "a", RECENT) is True
    assert st.marked("p") == set()
    st.mark_unread("p", "a")
    # A check with no reply time (a session nothing answered) clears it too.
    assert st.mark("p", "a", None) is True
    assert st.marked("p") == set()
    assert st.mark("p", "a", None) is False
    assert st.project("p") == {"a": RECENT}


def test_marking_does_not_seed_or_flood_an_unseeded_project(tmp_path):
    st = _store(tmp_path)
    st.mark_unread("p", "a")
    assert st.project("p") is None  # the first read still seeds history as checked
    rows = st.annotate("p", [{"session_id": "a", "last_reply_at": RECENT},
                             {"session_id": "b", "last_reply_at": RECENT}])
    assert [r["checked_reply_at"] for r in rows] == [RECENT, RECENT]
    assert [r["marked_unread"] for r in rows] == [True, False]


def test_marks_persist_and_old_entries_keep_their_shape(tmp_path):
    st = _store(tmp_path)
    st.seed_if_absent("p", [{"session_id": "a", "last_reply_at": RECENT}])
    st.mark_unread("p", "a")
    on_disk = json.loads((tmp_path / "checked.json").read_text())
    # Every project entry is still {session_key: reply_at}; the flags live
    # under their own key, which no project id can take (ids are proj_…).
    assert on_disk["p"] == {"a": RECENT}
    assert on_disk["marked_unread"] == {"p": ["a"]}
    assert _store(tmp_path).marked("p") == {"a"}
    # No marks left: the file is exactly the old shape again.
    st.mark("p", "a", RECENT)
    assert json.loads((tmp_path / "checked.json").read_text()) == {"p": {"a": RECENT}}


def test_an_old_file_loads_with_nothing_marked(tmp_path):
    (tmp_path / "checked.json").write_text(json.dumps({"p": {"a": RECENT}}))
    st = _store(tmp_path)
    assert st.marked("p") == set()
    assert st.project("p") == {"a": RECENT}
    rows = st.annotate("p", [{"session_id": "a", "last_reply_at": RECENT}])
    assert rows[0]["marked_unread"] is False


def test_a_file_an_old_daemon_rewrote_loads(tmp_path):
    """A v0.26.0 daemon reads ``marked_unread`` as a project whose entries
    are not strings, keeps ``{}`` and writes that back: the marks are gone,
    nothing else breaks."""
    (tmp_path / "checked.json").write_text(json.dumps({"p": {"a": RECENT}, "marked_unread": {}}))
    st = _store(tmp_path)
    assert st.marked("p") == set()
    assert st.project("marked_unread") is None
    assert st.project("p") == {"a": RECENT}


def test_the_old_loader_reads_a_file_with_marks(tmp_path):
    """Downgrade: v0.26.0's loader (the same filter as ``_load`` before #207)
    keeps every project's checked times and drops the flags."""
    st = _store(tmp_path)
    st.seed_if_absent("p", [{"session_id": "a", "last_reply_at": RECENT}])
    st.mark_unread("p", "a")
    raw = json.loads((tmp_path / "checked.json").read_text())
    old = {pid: {k: v for k, v in entries.items() if isinstance(k, str) and isinstance(v, str)}
           for pid, entries in raw.items() if isinstance(pid, str) and isinstance(entries, dict)}
    assert old["p"] == {"a": RECENT}
    assert old["marked_unread"] == {}


def test_carry_moves_the_checked_time_and_the_flag(tmp_path):
    st = _store(tmp_path)
    st.seed_if_absent("p", [{"session_id": "a", "last_reply_at": RECENT}])
    st.seed_if_absent("q", [])
    st.mark_unread("p", "a")
    st.carry("p", "q", "a")
    fresh = _store(tmp_path)  # as written to disk
    assert (fresh.project("p"), fresh.project("q")) == ({}, {"a": RECENT})
    assert (fresh.marked("p"), fresh.marked("q")) == (set(), {"a"})


def test_carry_keeps_the_later_time_and_the_source_flag(tmp_path):
    """The destination may hold an entry from an earlier stay."""
    st = _store(tmp_path)
    st.seed_if_absent("p", [{"session_id": "a", "last_reply_at": RECENT}])
    st.seed_if_absent("q", [{"session_id": "a", "last_reply_at": LATER}])
    st.mark_unread("q", "a")
    st.carry("p", "q", "a")
    assert st.project("q") == {"a": LATER}
    assert st.marked("q") == set()


def test_carry_never_seeds_the_destination(tmp_path):
    st = _store(tmp_path)
    st.seed_if_absent("p", [{"session_id": "a", "last_reply_at": RECENT}])
    st.carry("p", "q", "a")
    assert st.project("q") is None
