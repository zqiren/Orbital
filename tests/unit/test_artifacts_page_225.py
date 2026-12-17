# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Spec 225 phase 3: the Artifacts page's rule, index and listing."""

from __future__ import annotations

import json
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.context_page import artifacts as art
from agent_os.context_page import reader_docs as rd


@pytest.fixture(autouse=True)
def _fresh():
    rd.reset()
    yield
    rd.reset()


def _touch(ws, rel, data=b"x"):
    p = os.path.join(ws, *rel.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as fh:
        fh.write(data)


def _line(rel, ts, sid=None, *, kind="create", akind="running", sessions=None, ambiguous=False):
    attrib = {"kind": akind}
    if sessions is None and sid is not None:
        sessions = [{"session_id": sid, "agents": ["orbital"]}]
    if sessions is not None:
        attrib["sessions"] = sessions
    if ambiguous:
        attrib["ambiguous"] = True
    return {"v": 1, "ts": ts, "path": rel, "kind": kind, "attrib": attrib}


def _append(ws, rows):
    p = art.versions_path(ws)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _entry(sid, name, **kw):
    return {"session_id": sid, "session_uuid": kw.pop("uuid", sid), "name": name, "pinned_target": None,
            "trigger_type": None, "origin": None, "last_activity_at": "2026-12-17T00:00:00+00:00", **kw}


# -- the rule ---------------------------------------------------------------


@pytest.mark.parametrize("rel, ok", [
    ("docs/report.md", True),
    ("site/index.html", True),
    ("out.pdf", True),
    ("deck.pptx", True),
    ("sheet.xlsx", True),
    ("shots/a.png", True),
    ("shots/a.JPG", True),
    ("logo.svg", True),
    ("pic.webp", True),
    ("clip.mp4", False),          # video: the reader cannot play it
    ("data.csv", False),
    ("data.json", False),
    ("main.py", False),
    ("pic.bmp", False),           # not an image the preview shows
    (".claude/worktrees/x/docs/a.md", False),
    (".claude/worktrees/x/shots/a.png", False),
    ("orbital/PROJECT_STATE.md", False),
    (".hidden/a.md", False),
    ("docs/.draft.md", False),
    ("node_modules/pkg/README.md", False),
    ("web/dist/index.html", False),
    ("AGENTS.md", False),
    ("skills/x/SKILL.md", False),
    ("../outside.md", False),
    ("/abs/a.md", False),
])
def test_reader_document_rule(rel, ok):
    assert art.is_reader_document(rel) is ok


# -- the index --------------------------------------------------------------


def test_index_reads_incrementally_and_latest_credited_write_wins(tmp_path):
    ws = str(tmp_path / "ws")
    _append(ws, [_line("docs/a.md", "2026-12-01T00:00:00+00:00", "p_1", akind="tool")])
    items = rd.project_items(ws)
    assert set(items) == {"docs/a.md"}
    assert items["docs/a.md"].session_id == "p_1" and items["docs/a.md"].exact is True
    # A later write by another session moves it there; an ambiguous one and
    # an uncredited one do not count.
    _append(ws, [
        _line("docs/a.md", "2026-12-02T00:00:00+00:00", "p_2"),
        _line("docs/a.md", "2026-12-03T00:00:00+00:00", sessions=[
            {"session_id": "p_1", "agents": []}, {"session_id": "p_2", "agents": []}], ambiguous=True),
        _line("docs/a.md", "2026-12-04T00:00:00+00:00", akind="user"),
        _line("main.py", "2026-12-04T00:00:00+00:00", "p_2"),
    ])
    items = rd.project_items(ws)
    assert set(items) == {"docs/a.md"}
    it = items["docs/a.md"]
    assert (it.session_id, it.at, it.exact, it.first_at) == (
        "p_2", "2026-12-02T00:00:00+00:00", False, "2026-12-01T00:00:00+00:00")


def test_index_out_of_order_line_does_not_move_back(tmp_path):
    ws = str(tmp_path / "ws")
    _append(ws, [_line("a.md", "2026-12-05T00:00:00+00:00", "p_2"),
                 _line("a.md", "2026-12-01T00:00:00+00:00", "p_1")])
    assert rd.project_items(ws)["a.md"].session_id == "p_2"


def test_index_partial_line_waits_for_its_newline(tmp_path):
    ws = str(tmp_path / "ws")
    p = art.versions_path(ws)
    os.makedirs(os.path.dirname(p))
    full = json.dumps(_line("a.md", "2026-12-01T00:00:00+00:00", "p_1"))
    with open(p, "w") as fh:
        fh.write(full[:20])
    assert rd.project_items(ws) == {}
    with open(p, "a") as fh:
        fh.write(full[20:] + "\n")
    assert set(rd.project_items(ws)) == {"a.md"}


def test_index_reads_again_when_the_file_shrinks_or_is_replaced(tmp_path):
    ws = str(tmp_path / "ws")
    _append(ws, [_line("a.md", "2026-12-01T00:00:00+00:00", "p_1"),
                 _line("b.md", "2026-12-01T00:00:00+00:00", "p_1")])
    assert set(rd.project_items(ws)) == {"a.md", "b.md"}
    # The store's prune rewrites the file (atomic replace: a new inode).
    p = art.versions_path(ws)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(json.dumps(_line("b.md", "2026-12-02T00:00:00+00:00", "p_2")) + "\n")
    os.replace(tmp, p)
    items = rd.project_items(ws)
    assert set(items) == {"b.md"} and items["b.md"].session_id == "p_2"


def test_seen_line_of_a_binary_counts_as_its_creation(tmp_path):
    ws = str(tmp_path / "ws")
    _append(ws, [_line("shots/a.png", "2026-12-01T00:00:00+00:00", "p_1", kind="seen"),
                 _line("b.md", "2026-12-01T00:00:00+00:00", "p_1", kind="baseline"),
                 _line("c.md", "2026-12-01T00:00:00+00:00", "p_1", kind="delete")])
    assert set(rd.project_items(ws)) == {"shots/a.png"}


def test_capture_folder_images_are_dropped_documents_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "CAPTURE_IMAGES", 3)
    ws = str(tmp_path / "ws")
    rows = [_line(f"rig/frames/{i:04d}.png", f"2026-12-01T00:00:0{i}+00:00", "p_1") for i in range(3)]
    rows.append(_line("rig/frames/notes.md", "2026-12-01T00:00:00+00:00", "p_1"))
    rows.append(_line("shots/one.png", "2026-12-01T00:00:00+00:00", "p_1"))
    _append(ws, rows)
    assert len([p for p in rd.project_items(ws) if p.startswith("rig/frames/0")]) == 3
    # The fourth image makes it a capture: all its images go, at once and
    # for good; its document and other folders stay.
    _append(ws, [_line("rig/frames/0003.png", "2026-12-01T00:00:09+00:00", "p_1"),
                 _line("rig/frames/0004.png", "2026-12-01T00:00:09+00:00", "p_1")])
    assert set(rd.project_items(ws)) == {"rig/frames/notes.md", "shots/one.png"}


def test_plain_prefilter_never_drops_an_escaped_path(tmp_path):
    ws = str(tmp_path / "ws")
    _append(ws, [_line("docs/报告.md", "2026-12-01T00:00:00+00:00", "p_1")])
    assert set(rd.project_items(ws)) == {"docs/报告.md"}


# -- the listing ------------------------------------------------------------


def _project(tmp_path, pid, name=None, **kw):
    ws = str(tmp_path / pid)
    os.makedirs(ws, exist_ok=True)
    return {"project_id": pid, "name": name or pid, "workspace": ws, **kw}


def test_listing_groups_by_session_newest_first(tmp_path):
    a = _project(tmp_path, "pa", "Alpha")
    b = _project(tmp_path, "pb", "Beta", is_scratch=True)
    for rel in ("r1.md", "s/1.png", "s/2.png"):
        _touch(a["workspace"], rel)
    _touch(b["workspace"], "note.md")
    _append(a["workspace"], [
        _line("r1.md", "2026-12-01T00:00:00+00:00", "pa_1", akind="tool"),
        _line("s/1.png", "2026-12-03T00:00:00+00:00", "pa_2"),
        _line("s/2.png", "2026-12-04T00:00:00+00:00", "pa_2"),
    ])
    _append(b["workspace"], [_line("note.md", "2026-12-02T00:00:00+00:00", "pb_1")])
    sessions = {"pa": [_entry("pa_1", "Report"), _entry("pa_2", "Shots", pinned_target="claude-code")],
                "pb": [_entry("pb_1", "Quick")]}
    out = rd.list_artifacts([a, b], lambda pid: sessions[pid])
    assert [(s["session_id"], s["total"]) for s in out["sessions"]] == [("pa_2", 2), ("pb_1", 1), ("pa_1", 1)]
    first = out["sessions"][0]
    assert first["name"] == "Shots" and first["agent"] == "claude-code" and first["listed"] is True
    assert first["project_name"] == "Alpha" and first["scratch"] is False
    assert [i["name"] for i in first["items"]] == ["2.png", "1.png"]
    assert first["items"][0]["kind"] == "image" and first["items"][0]["attrib"] == "inferred"
    assert out["sessions"][1]["scratch"] is True
    assert out["sessions"][2]["items"][0]["attrib"] == "exact"
    assert out["next_cursor"] is None


def test_edited_again_moves_to_the_later_session_and_the_top(tmp_path):
    a = _project(tmp_path, "pa")
    _touch(a["workspace"], "r.md")
    _touch(a["workspace"], "z.md")
    _append(a["workspace"], [
        _line("r.md", "2026-12-01T00:00:00+00:00", "pa_1"),
        _line("z.md", "2026-12-02T00:00:00+00:00", "pa_1"),
        _line("r.md", "2026-12-03T00:00:00+00:00", "pa_2"),
    ])
    out = rd.list_artifacts([a], lambda pid: [_entry("pa_1", "One"), _entry("pa_2", "Two")])
    assert [(s["session_id"], [i["path"] for i in s["items"]]) for s in out["sessions"]] == [
        ("pa_2", ["r.md"]), ("pa_1", ["z.md"])]


def test_search_matches_file_session_and_project_names(tmp_path):
    a = _project(tmp_path, "pa", "Marketing")
    for rel in ("launch-notes.md", "other.md", "x.md"):
        _touch(a["workspace"], rel)
    _append(a["workspace"], [
        _line("launch-notes.md", "2026-12-01T00:00:00+00:00", "pa_1"),
        _line("other.md", "2026-12-01T00:00:01+00:00", "pa_1"),
        _line("x.md", "2026-12-01T00:00:02+00:00", "pa_2"),
    ])
    entries = [_entry("pa_1", "Pricing"), _entry("pa_2", "Release train")]
    pick = lambda q: [(s["session_id"], [i["path"] for i in s["items"]])  # noqa: E731
                      for s in rd.list_artifacts([a], lambda pid: entries, q=q)["sessions"]]
    assert pick("LAUNCH") == [("pa_1", ["launch-notes.md"])]          # file name
    assert pick("release") == [("pa_2", ["x.md"])]                     # session name: all its files
    assert pick("market") == [("pa_2", ["x.md"]), ("pa_1", ["other.md", "launch-notes.md"])]  # project
    assert pick("nothing") == []


def test_project_filter_and_session_paging(tmp_path):
    a = _project(tmp_path, "pa")
    b = _project(tmp_path, "pb")
    rows = []
    for i in range(130):
        rel = f"shots/{i:03d}.png"
        _touch(a["workspace"], rel)
        rows.append(_line(rel, f"2026-12-01T00:{i // 60:02d}:{i % 60:02d}+00:00", "pa_1"))
    _append(a["workspace"], rows)
    _touch(b["workspace"], "b.md")
    _append(b["workspace"], [_line("b.md", "2026-12-09T00:00:00+00:00", "pb_1")])
    ses = {"pa": [_entry("pa_1", "Shots")], "pb": [_entry("pb_1", "B")]}
    out = rd.list_artifacts([a, b], ses.get, project_id="pa")
    assert [s["session_id"] for s in out["sessions"]] == ["pa_1"]
    assert out["sessions"][0]["total"] == 130 and len(out["sessions"][0]["items"]) == 8
    page1 = rd.list_artifacts([a, b], ses.get, session="pa/pa_1")
    assert len(page1["sessions"][0]["items"]) == 60 and page1["next_cursor"] == "60"
    assert page1["sessions"][0]["items"][0]["path"] == "shots/129.png"
    page3 = rd.list_artifacts([a, b], ses.get, session="pa/pa_1", cursor="120")
    assert len(page3["sessions"][0]["items"]) == 10 and page3["next_cursor"] is None
    assert page3["sessions"][0]["items"][-1]["path"] == "shots/000.png"


def test_session_lookup_by_uuid_and_unknown_session_has_no_link(tmp_path):
    a = _project(tmp_path, "pa")
    _touch(a["workspace"], "a.md")
    _touch(a["workspace"], "b.md")
    _append(a["workspace"], [_line("a.md", "2026-12-01T00:00:00+00:00", "uuid-1"),
                             _line("b.md", "2026-12-02T00:00:00+00:00", "pa_gone")])
    out = rd.list_artifacts([a], lambda pid: [_entry("pa_1", "Known", uuid="uuid-1")])
    by = {s["session_id"]: s for s in out["sessions"]}
    assert by["pa_1"]["listed"] is True and by["pa_1"]["name"] == "Known"
    assert by["pa_gone"]["listed"] is False and by["pa_gone"]["name"] is None


def test_missing_file_is_dropped_at_list_time(tmp_path):
    a = _project(tmp_path, "pa")
    _touch(a["workspace"], "kept.md")
    _append(a["workspace"], [_line("kept.md", "2026-12-01T00:00:00+00:00", "pa_1"),
                             _line("gone.md", "2026-12-02T00:00:00+00:00", "pa_1"),
                             _line("only-gone.md", "2026-12-03T00:00:00+00:00", "pa_2")])
    out = rd.list_artifacts([a], lambda pid: [_entry("pa_1", "One"), _entry("pa_2", "Two")])
    assert [(s["session_id"], s["total"], [i["path"] for i in s["items"]]) for s in out["sessions"]] == [
        ("pa_1", 1, ["kept.md"])]
    assert set(rd.project_items(a["workspace"])) == {"kept.md"}


def test_cursor_pages_sessions(tmp_path):
    a = _project(tmp_path, "pa")
    rows, entries = [], []
    for i in range(5):
        _touch(a["workspace"], f"d{i}.md")
        rows.append(_line(f"d{i}.md", f"2026-12-0{i + 1}T00:00:00+00:00", f"pa_{i}"))
        entries.append(_entry(f"pa_{i}", f"S{i}"))
    _append(a["workspace"], rows)
    one = rd.list_artifacts([a], lambda pid: entries, limit_sessions=2)
    assert [s["session_id"] for s in one["sessions"]] == ["pa_4", "pa_3"] and one["next_cursor"] == "2"
    two = rd.list_artifacts([a], lambda pid: entries, limit_sessions=2, cursor=one["next_cursor"])
    assert [s["session_id"] for s in two["sessions"]] == ["pa_2", "pa_1"]


# -- the route --------------------------------------------------------------


class _Store:
    def __init__(self, projects):
        self.projects = projects

    def list_projects(self):
        return list(self.projects)


class _Manager:
    def __init__(self, sessions):
        self.sessions = sessions

    def list_sessions(self, pid):
        return self.sessions.get(pid, [])


def test_route_respects_the_privacy_toggle_unless_named(tmp_path):
    from agent_os.api.routes import artifacts as route
    a = _project(tmp_path, "pa")
    b = _project(tmp_path, "pb", workbench_exclude_global=True)
    for p in (a, b):
        _touch(p["workspace"], "d.md")
        _append(p["workspace"], [_line("d.md", "2026-12-01T00:00:00+00:00", p["project_id"] + "_1")])
    route.configure(_Store([a, b]), _Manager({"pa": [_entry("pa_1", "A")], "pb": [_entry("pb_1", "B")]}))
    app = FastAPI()
    app.include_router(route.router)
    c = TestClient(app)
    r = c.get("/api/v2/artifacts")
    assert r.status_code == 200
    assert [s["project_id"] for s in r.json()["sessions"]] == ["pa"]
    assert [s["project_id"] for s in c.get("/api/v2/artifacts", params={"project_id": "pb"}).json()["sessions"]] == ["pb"]
    one = c.get("/api/v2/artifacts", params={"session": "pb/pb_1"}).json()
    assert one["sessions"][0]["total"] == 1 and one["sessions"][0]["items"][0]["path"] == "d.md"
    assert c.get("/api/v2/artifacts", params={"limit_sessions": 0}).status_code == 422


def test_index_reads_in_blocks_across_line_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "_BLOCK", 7)
    ws = str(tmp_path / "ws")
    _append(ws, [_line(f"d/{i}.md", f"2026-12-01T00:00:{i:02d}+00:00", "p_1") for i in range(25)])
    assert set(rd.project_items(ws)) == {f"d/{i}.md" for i in range(25)}
    _append(ws, [_line("d/late.md", "2026-12-02T00:00:00+00:00", "p_2")])
    assert rd.project_items(ws)["d/late.md"].session_id == "p_2"
