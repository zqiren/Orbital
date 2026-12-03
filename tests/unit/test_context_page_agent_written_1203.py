# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every file an agent is recorded writing is drawn, whatever its format
(2026-12-03).

An imported project whose sessions wrote ``.json`` / ``.txt`` / ``.cjs``
files drew a bare trunk and an empty orbit: only documents counted. Now a
file the file history attributes to a session, or an imported session's own
write tools created or edited, is listed when it is code, markup, config,
data or a script, each marked ``document`` (the reading list: Markdown, HTML,
documents, video) or not. Still never listed: the agents' own folders, the
instruction files, a path that leaves the folder; and of what is not a
document, media, fonts, binaries and logs (a film rig's 33,818 frame
captures swamped Orbital-marketing), anything under a dependency / build
folder or a hidden one, and hidden files. A document an agent wrote is
listed exactly when the documents-only rule (v0.26.0) listed it (its
``docs/build/`` pages vanished on Orbital-plugin). A file no agent is
recorded writing keeps the documents-only rule.

The cap of 5,000 holds for the whole answer: every document first (the
agents', then the folder's own), then the agents' most recently written
other files; the per-agent and per-session figures count every file the
rule takes, listed or not, and nothing it does not take. Nothing the
documents-only rule listed goes missing unless that rule capped it too.
"""

from __future__ import annotations

import os

import pytest

from agent_os.context_page import artifacts as art
from agent_os.context_page import memory
from agent_os.context_page import page


def _entry(sid, **kw):
    e = {"session_id": sid, "session_uuid": sid, "last_activity_at": "2026-11-26T10:00:00+00:00",
         "pinned_target": None, "trigger_type": None, "origin": None, "name": sid}
    e.update(kw)
    return e


def _v(rel, sid="s1", agent="orbital", ts="2026-11-25T10:00:00+00:00", kind="create"):
    return {"path": rel, "ts": ts, "kind": kind, "sessions": [{"session_id": sid, "agents": [agent]}],
            "user": False, "orbital": False}


def _mem(ws):
    return {"exists": False, "loads": 0, "files": [memory.read_file(ws, k) for k in memory.FILES]}


def _build(ws, *, entries=None, versions=(), native_written=None, found=None):
    os.makedirs(ws, exist_ok=True)
    return page.build(workspace=ws, entries=entries if entries is not None else [_entry("s1")], ledger={},
                      native={}, native_paths={}, native_written=native_written or {}, versions=list(versions),
                      mem=_mem(ws), unfinished={}, today="2026-11-29", found=found)


# -- the rule for a file an agent wrote ----------------------------------------------------------


@pytest.mark.parametrize("rel,ok", [
    # code, markup, config, data, scripts; documents
    ("src/app.py", True), ("female-chart.json", True), ("notes.txt", True), ("relationship-months.cjs", True),
    ("data.csv", True), ("docs/plan.md", True), ("cut/final.mp4", True), ("Makefile", True),
    ("runs/a.raw.jsonl", True), ("conf/app.yaml", True), ("icons/logo.svg", True), ("styles/site.css", True),
    ("recaps/r1.size", True),
    # media, fonts, archives / binaries, logs: never, whoever wrote them
    ("shot.png", False), ("film-v3/assets/f000234.jpg", False), ("storyboard/film/t_61.6.JPG", False),
    ("a/b.webp", False), ("voice/take1.wav", False), ("music/bed.mp3", False), ("fonts/Inter.woff2", False),
    ("fonts/x.ttf", False), ("dist.zip", False), ("out/app.tar.gz", False), ("bin/tool.exe", False),
    ("lib/x.dylib", False), ("store/app.db", False), ("store/app.db-wal", False), ("model/w.safetensors", False),
    ("runs/r1.log", False), ("runs/r1.out", False), ("runs/r1.err", False),
    # the agents' own folders and the instruction files
    ("orbital/DECISIONS.md", False), ("orbital/tools/x.py", False), (".claude/x.py", False), ("a/.codex/x.json", False),
    ("AGENTS.md", False), ("CLAUDE.md", False), ("sub/skill.md", False), (".claude/notes.md", False),
    # dependencies, build output, caches; hidden folders and hidden files (not a document)
    ("node_modules/pkg/index.js", False), ("web/node_modules/x.js", False), ("dist/app.js", False),
    ("a/build/x.o", False), ("pkg/__pycache__/m.pyc", False), ("venv/lib/x.py", False),
    (".hidden/x.py", False), ("src/.cache/x.json", False), (".env", False), ("src/.eslintrc.json", False),
    ("docs/build/gen.py", False),
    # a document: exactly as the documents-only rule took it, whatever folder it is in
    ("docs/build/backend-api.md", True), ("docs/build/night-1127/check.md", True), ("dist/report.pdf", True),
    ("node_modules/pkg/README.md", True), (".lint-tmp-a1.md", True), ("src/.cache/notes.md", True),
    ("build/cut.mp4", True),
    # paths that leave the folder
    ("../x.py", False), ("/abs/x.py", False), ("C:/x.py", False), ("", False), (None, False),
])
def test_what_an_agent_wrote_is_drawn(rel, ok):
    assert art.is_drawn(rel) is ok


def test_the_documents_rule_is_unchanged():
    assert art.is_artifact("docs/plan.md") and art.is_artifact("cut/final.mp4")
    assert not art.is_artifact("src/app.py") and not art.is_artifact("data.json")


def test_code_an_agent_wrote_is_listed_and_marked(tmp_path):
    ws = str(tmp_path / "ws")
    for rel in ("src/app.py", "docs/plan.md", "data/out.json"):
        os.makedirs(os.path.dirname(os.path.join(ws, rel)), exist_ok=True)
        open(os.path.join(ws, rel), "w").close()
    entries = [_entry("s1", pinned_target="claude-code"),
               _entry("imp_codex_x", imported={"agent": "codex", "native_id": "x"})]
    versions = [
        _v("src/app.py", agent="claude-code"),
        _v("src/app.py", agent="claude-code", ts="2026-11-26T10:00:00+00:00", kind="modify"),
        _v("docs/plan.md", agent="claude-code"),
        _v("node_modules/x/index.js", agent="claude-code"),       # a dependency: never
        _v(".venv/lib/site.py", agent="claude-code"),             # hidden: never
        _v("orbital/LESSONS.md", agent="claude-code", kind="modify"),  # memory: never
    ]
    native = {"imp_codex_x": {"data/out.json": (2, True), "AGENTS.md": (1, False), "src/app.py": (1, False)}}
    # an unattributed code file the folder holds stays out (only documents are found)
    out = _build(ws, entries=entries, versions=versions, native_written=native,
                 found={"docs/plan.md": "2026-11-20T00:00:00+00:00", "loose.md": "2026-11-21T00:00:00+00:00",
                        "loose.py": "2026-11-21T00:00:00+00:00"})
    arts = {a["rel"]: a for a in out["artifacts"]}
    assert set(arts) == {"src/app.py", "docs/plan.md", "data/out.json", "loose.md"}
    assert arts["src/app.py"]["document"] is False and arts["data/out.json"]["document"] is False
    assert arts["docs/plan.md"]["document"] is True and arts["loose.md"]["document"] is True
    assert arts["src/app.py"]["agents"] == {"claude-code": 2, "codex": 1} and arts["src/app.py"]["sessions"] == 2
    assert arts["data/out.json"]["agents"] == {"codex": 2} and arts["data/out.json"]["exists"] is True
    assert arts["loose.md"]["agents"] == {}
    by = {s["id"]: s for s in out["sessions"]}
    assert by["s1"]["artifacts"] == 2 and by["imp_codex_x"]["artifacts"] == 2
    assert out["by_agent"]["claude-code"]["artifacts"] == 2 and out["by_agent"]["claude-code"]["edits"] == 3
    assert out["by_agent"]["codex"]["artifacts"] == 2
    assert "artifacts_left_out" not in out


def test_a_document_is_drawn_exactly_when_the_documents_only_rule_took_it():
    """The documents-only rule (v0.26.0) listed an agent's file when
    ``is_artifact(confined(rel))``; whatever folder it was in. ``is_drawn``
    takes every such file, and of documents nothing else."""
    rels = ["docs/build/backend-api.md", "a/dist/x.pdf", "node_modules/p/README.md", ".lint-tmp-1.md",
            ".hidden/notes.md", "src/__pycache__/r.html", "venv/doc.md", "x/out/cut.mp4", "deep/target/s.pptx",
            "orbital/LESSONS.md", ".codex/a.md", "AGENTS.md", "sub/CLAUDE.md", "../up.md", "/abs/x.md",
            "C:/x.md", "docs/plan.md", "docs\\win\\page.md"]
    for rel in rels:
        old = art.confined(rel) is not None and art.is_artifact(art.confined(rel))
        if art.is_artifact(rel) or old:
            assert art.is_drawn(rel) is old, rel


def test_the_formats_left_out_are_never_documents():
    assert not set(art.NOT_DRAWN) & set(art.EXTENSIONS)
    assert not any(e.endswith(art.NOT_DRAWN) for e in art.EXTENSIONS)


def test_bulk_media_an_agent_wrote_is_neither_listed_nor_counted(tmp_path):
    """Orbital-marketing: a film rig's frame captures, credited by the file
    history to the session running while they were written, were 4,362 of
    the 5,000 files listed. Plugin: 449 screenshots and the probe's logs."""
    ws = str(tmp_path / "ws")
    entries = [_entry("s1", pinned_target="claude-code"), _entry("s2"),
               _entry("imp_codex_x", imported={"agent": "codex", "native_id": "x"})]
    versions = [_v(f"asset-library/_wip/film-v3/assets/f{i:06d}.jpg", sid="s1", agent="claude-code") for i in range(50)]
    versions += [_v("asset-library/_wip/film-v3/render.py", sid="s1", agent="claude-code"),
                 _v("asset-library/_wip/film-v3/cut.mp4", sid="s1", agent="claude-code"),
                 _v("asset-library/_wip/film-v3/run.log", sid="s1", agent="claude-code"),
                 _v("fonts/Inter.woff2", sid="s1", agent="claude-code"),
                 _v("shots/s1.png", sid="s2", agent="pi")]                 # s2's only write
    native = {"imp_codex_x": {"prototypes/launcher/shots/a.png": (1, True), "prototypes/launcher/app.tsx": (2, True),
                              "evidence/r1.raw.jsonl": (1, True), "evidence/r1.log": (1, True)}}
    out = _build(ws, entries=entries, versions=versions, native_written=native)
    rels = sorted(a["rel"] for a in out["artifacts"])
    assert rels == ["asset-library/_wip/film-v3/cut.mp4", "asset-library/_wip/film-v3/render.py",
                    "evidence/r1.raw.jsonl", "prototypes/launcher/app.tsx"]
    by = {s["id"]: s for s in out["sessions"]}
    assert by["s1"]["artifacts"] == 2 and by["imp_codex_x"]["artifacts"] == 2 and by["s2"]["artifacts"] == 0
    assert by["s2"]["agents"] == ["orbital"]                   # writing only a screenshot is not working on it
    assert out["by_agent"]["claude-code"]["artifacts"] == 2 and out["by_agent"]["claude-code"]["edits"] == 2
    assert out["by_agent"]["codex"]["artifacts"] == 2
    assert "pi" not in out["by_agent"]
    assert "artifacts_left_out" not in out


def _old_rule(versions, native_written, found, ids, cap):
    """What the documents-only rule (v0.26.0 ``build``) listed: every
    document an agent wrote, uncapped, then the newest of the folder's own
    documents in what was left of ``cap``. ``(listed, capped)``."""
    agents = set()
    for v in versions:
        rel = art.confined(v["path"])
        if rel is not None and art.is_artifact(rel) and v["sessions"]:
            agents.add(rel)
    for sid, written in native_written.items():
        if sid in ids:
            for raw in written:
                rel = art.confined(raw)
                if rel is not None and art.is_artifact(rel):
                    agents.add(rel)
    ground = sorted(((at, rel) for rel, at in found.items() if rel not in agents and art.is_artifact(rel)),
                    reverse=True)
    room = max(0, cap - len(agents))
    return agents | {rel for _at, rel in ground[:room]}, {rel for _at, rel in ground[room:]}


@pytest.mark.parametrize("own_docs", [10, 40])
def test_nothing_the_documents_only_rule_listed_goes_missing(tmp_path, monkeypatch, own_docs):
    """A mixed folder: the agents' documents (in a build folder, hidden, under
    node_modules too), their code, bulk media and logs, and the folder's own
    documents; with room for all of the old rule's files (10) and with the
    old rule capping its own (40)."""
    cap = 20
    monkeypatch.setattr(page, "MAX_ARTIFACTS", cap)
    ws = str(tmp_path / "ws")
    entries = [_entry("s1", pinned_target="claude-code"),
               _entry("imp_codex_x", imported={"agent": "codex", "native_id": "x"})]
    old_at = "2026-09-01T00:00:00+00:00"
    versions = [_v(rel, ts=old_at, agent="claude-code") for rel in
                ("docs/build/backend-api.md", ".lint-tmp-a.md", "notes/plan.md", "node_modules/pkg/README.md",
                 "cut/final.mp4", "orbital/LESSONS.md", "AGENTS.md")]
    versions += [_v(f"src/c{i}.py", ts=_at(100 + i), agent="claude-code") for i in range(30)]
    versions += [_v(f"film/f{i:06d}.jpg", ts=_at(200 + i), agent="claude-code") for i in range(200)]
    versions += [_v(f"logs/r{i}.log", ts=_at(300 + i), agent="claude-code") for i in range(10)]
    versions.append({"path": "nobody.md", "ts": _at(400), "kind": "create", "sessions": [], "user": True,
                     "orbital": False})
    native = {"imp_codex_x": {"imp/report.md": (1, True), "imp/tool.ts": (1, True)}}
    found = {f"own/o{i:02d}.md": _at(i) for i in range(own_docs)}
    found.update({"notes/plan.md": _at(5), "nobody.md": _at(400), "README.md": _at(90)})
    out = _build(ws, entries=entries, versions=versions, native_written=native, found=found)
    new = {a["rel"] for a in out["artifacts"]}
    old, capped = _old_rule(versions, native, found, {"s1", "imp_codex_x"}, cap)
    assert old - new == set()
    assert len(new) == cap
    assert {"docs/build/backend-api.md", ".lint-tmp-a.md", "node_modules/pkg/README.md", "README.md"} <= new
    assert not any(r.endswith((".jpg", ".log")) for r in new)
    # what the old rule capped itself may be capped again, never more of it listed than room allows
    every = len(old) + len(capped) + 31          # + the agents' 31 code files
    assert out["artifacts_left_out"] == every - cap
    assert out["by_agent"]["claude-code"]["artifacts"] == 5 + 30 and out["by_agent"]["codex"]["artifacts"] == 2


def test_a_recorded_path_that_leaves_the_folder_is_still_dropped(tmp_path):
    ws = str(tmp_path / "ws")
    out = _build(ws, versions=[_v("../outside.py"), _v("ok.py")],
                 native_written={})
    assert [a["rel"] for a in out["artifacts"]] == ["ok.py"]


# -- the cap holds for the whole answer ------------------------------------------------------------


def _at(i):
    return f"2026-10-{1 + i // 24:02d}T{i % 24:02d}:00:00+00:00"       # later i = newer


def test_past_the_cap_every_document_first_then_the_newest(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "MAX_ARTIFACTS", 6)
    ws = str(tmp_path / "ws")
    # three OLD documents, eight newer code files, two unattributed documents
    versions = [_v(f"docs/d{i}.md", ts=_at(i)) for i in range(3)]
    versions += [_v(f"src/c{i}.py", ts=_at(10 + i)) for i in range(8)]
    found = {"own/a.md": _at(50), "own/b.md": _at(51)}
    out = _build(ws, versions=versions, found=found)
    rels = [a["rel"] for a in out["artifacts"]]
    assert len(rels) == 6
    # the agents' documents, then the folder's own, then the newest code in what is left
    assert rels == ["src/c7.py", "docs/d2.md", "docs/d1.md", "docs/d0.md", "own/b.md", "own/a.md"]
    assert out["artifacts_left_out"] == 8 - 1
    # every figure still counts everything the agent wrote
    assert out["by_agent"]["orbital"]["artifacts"] == 11
    assert out["sessions"][0]["artifacts"] == 11
    # the agents' files newest first, then the folder's own newest first
    ats = [a["at"] for a in out["artifacts"] if a["agents"]]
    assert ats == sorted(ats, reverse=True)


def test_past_the_cap_with_documents_alone_the_newest_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "MAX_ARTIFACTS", 3)
    ws = str(tmp_path / "ws")
    versions = [_v(f"docs/d{i}.md", ts=_at(i)) for i in range(5)] + [_v("src/new.py", ts=_at(99))]
    out = _build(ws, versions=versions)
    assert sorted(a["rel"] for a in out["artifacts"]) == ["docs/d2.md", "docs/d3.md", "docs/d4.md"]
    assert out["artifacts_left_out"] == 3


def test_the_folder_s_own_documents_come_before_the_agents_other_files(tmp_path, monkeypatch):
    """Orbital-marketing: 5,000 agent-written non-documents filled the cap and
    664 of the folder's own documents the old rule drew (README.md, drafts)
    vanished. A document is never left out for a file that is not one."""
    monkeypatch.setattr(page, "MAX_ARTIFACTS", 5)
    ws = str(tmp_path / "ws")
    versions = [_v("a.py", ts=_at(1)), _v("b.json", ts=_at(2))]
    found = {f"own/f{i}.md": _at(10 + i) for i in range(4)}
    out = _build(ws, versions=versions, found=found)
    rels = [a["rel"] for a in out["artifacts"]]
    assert rels == ["b.json", "own/f3.md", "own/f2.md", "own/f1.md", "own/f0.md"]
    assert out["artifacts_left_out"] == 1
    # more of the folder's own documents than room: no code at all, the newest documents
    found = {f"own/f{i}.md": _at(10 + i) for i in range(6)}
    out = _build(ws, versions=versions, found=found)
    assert [a["rel"] for a in out["artifacts"]] == [f"own/f{i}.md" for i in range(5, 0, -1)]
    assert out["artifacts_left_out"] == 2 + 1
    assert out["by_agent"]["orbital"]["artifacts"] == 2


def test_only_the_listed_files_are_asked_whether_they_exist(tmp_path, monkeypatch):
    """A big repo's code: the files the cap leaves out cost no stat."""
    monkeypatch.setattr(page, "MAX_ARTIFACTS", 4)
    ws = str(tmp_path / "ws")
    asked = []
    real = os.path.isfile
    monkeypatch.setattr(page.os.path, "isfile", lambda p: asked.append(p) or real(p))
    out = _build(ws, versions=[_v(f"src/c{i}.py", ts=_at(i)) for i in range(40)])
    assert len(out["artifacts"]) == 4 and out["artifacts_left_out"] == 36
    assert len(asked) == 4


def test_the_route_does_not_serve_an_answer_stored_before_the_mark():
    from agent_os.api.routes import context_page as route
    assert route.STORE_VERSION >= 4     # 5: the commands' files (test_context_page_commands_1203.py)


def test_the_route_does_not_serve_an_answer_built_before_media_and_the_documents_order():
    """6: media, fonts, binaries and logs no longer listed or counted, every
    document an agent wrote listed as the documents-only rule did, every
    document before the agents' other files under the cap."""
    from agent_os.api.routes import context_page as route
    assert route.STORE_VERSION >= 6
