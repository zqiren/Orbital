# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Files an imported session's commands made are drawn on the project page
(2026-12-03).

A Codex session that ran ``node chart.cjs > work/male-chart.json`` made a
file no write tool recorded: the page left 6 of 8 such files undrawn on a
real imported project. The history scanner now finds them
(``onboarding/commands_made.py``, the Orbit plugin's ``made_by_commands``
rule ported): a file under the folder the session ran in, born while it ran,
and named in its transcript (a document by its name, anything else by its
folder and name). A copy of an older file, an app's page, the session's own
write tools' files and the folders the page never draws do not count. The
page credits such a file only when no other session claims it.

Synthetic transcripts and folders only; the file's birth time is the
modified time here (``_born`` patched) so the tests run the same on every
system.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

import pytest

from agent_os.context_page import memory
from agent_os.context_page import page
from agent_os.onboarding import commands_made as cm
from agent_os.onboarding import history as h
from agent_os.onboarding.history_paths import HistoryEnv
from agent_os.onboarding.history_types import HistorySession

START = "2026-10-07T12:27:15+00:00"
END = "2026-10-07T13:41:51+00:00"
INSIDE = datetime(2026, 10, 7, 12, 37, 37, tzinfo=timezone.utc).timestamp()
BEFORE = datetime(2026, 10, 1, 9, 0, 0, tzinfo=timezone.utc).timestamp()


@pytest.fixture(autouse=True)
def _birth_is_mtime(monkeypatch):
    monkeypatch.setattr(cm, "_born", lambda st: st.st_mtime)
    monkeypatch.setattr(cm, "_birth_known", True)


def _file(root, rel, text="x", at=INSIDE):
    path = os.path.join(str(root), *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.utime(path, (at, at))
    return path


def _made(root, text, *, written=(), start=START, end=END):
    """``made_by_commands`` over one folder and one transcript text."""
    data = text.encode("utf-8") if isinstance(text, str) else text
    out = cm.made_by_commands(roots=(os.path.normpath(str(root)),), start=start, end=end, written=written,
                              chunks=lambda: iter([data]), disk=cm.Disk())
    return {os.path.relpath(p, str(root)).replace(os.sep, "/"): at for p, at in out.items()}


def _env(home):
    return HistoryEnv.for_home(str(home), temp_roots=("/nope",))


# -- the rule ------------------------------------------------------------------------------------------


def test_a_file_born_while_it_ran_and_named_by_folder_and_name_is_made_by_it(tmp_path):
    ws = tmp_path / "ws"
    _file(ws, "work/male-chart.json")
    _file(ws, "work/male-chart.txt")
    got = _made(ws, 'node run-chart.js > work/male-chart.json && node dump.js --output=work/male-chart.txt')
    assert sorted(got) == ["work/male-chart.json", "work/male-chart.txt"]
    assert got["work/male-chart.json"] == datetime.fromtimestamp(INSIDE, timezone.utc).isoformat()


def test_anything_but_a_document_needs_its_folder_a_document_only_its_name(tmp_path):
    ws = tmp_path / "ws"
    _file(ws, "work/out.json")
    _file(ws, "work/report.pdf")
    _file(ws, "cut/final.mp4")
    # "out.json" alone names an out.json in every folder; a PDF or a video is named by its name
    assert sorted(_made(ws, "wrote out.json, report.pdf and final.mp4")) == ["cut/final.mp4", "work/report.pdf"]


def test_more_folders_when_another_file_shares_the_folder_and_name(tmp_path):
    ws = tmp_path / "ws"
    _file(ws, "rig/site/index.html", "<p>a</p>")
    _file(ws, "demo/site/index.html", "<p>b</p>", at=BEFORE)
    assert _made(ws, "built site/index.html") == {}
    assert list(_made(ws, "built rig/site/index.html")) == ["rig/site/index.html"]


def test_a_file_born_before_the_session_is_not_its(tmp_path):
    ws = tmp_path / "ws"
    _file(ws, "work/old.json", at=BEFORE)
    _file(ws, "work/late.json", at=datetime(2026, 10, 7, 13, 42, 40, tzinfo=timezone.utc).timestamp())
    _file(ws, "work/early.json", at=datetime(2026, 10, 7, 12, 27, 12, tzinfo=timezone.utc).timestamp())
    # the slack: 5 s before the first record, 60 s after the last
    assert sorted(_made(ws, "work/old.json work/late.json work/early.json")) == ["work/early.json", "work/late.json"]


def test_a_name_is_found_whole_never_inside_a_longer_one(tmp_path):
    ws = tmp_path / "ws"
    _file(ws, "BP.pdf")
    _file(ws, "work/a.json")
    assert _made(ws, "Orbital-BP.pdf and work/a.json.bak and mywork/a.json") == {}
    assert sorted(_made(ws, '"BP.pdf." then (work/a.json)')) == ["BP.pdf", "work/a.json"]


def test_names_in_chinese_with_spaces_escaped_or_windows_separators_are_found(tmp_path):
    ws = tmp_path / "ws"
    _file(ws, "报告 终稿.pdf")
    _file(ws, "work/女命.txt")
    _file(ws, "work/c+242ms.csv")
    text = json.dumps({"cmd": "python make.py > 报告\\ 终稿.pdf; type work\\女命.txt; ls work\\c+242ms.csv"},
                      ensure_ascii=False)
    assert sorted(_made(ws, text)) == ["work/c+242ms.csv", "work/女命.txt", "报告 终稿.pdf"]
    # JSON-escaped non-Latin text, as a Python writer leaves it
    ascii_text = json.dumps({"cmd": "cat > work/女命.txt"}, ensure_ascii=True)
    assert list(_made(ws, ascii_text)) == ["work/女命.txt"]


def test_its_own_write_tools_files_are_theirs(tmp_path):
    ws = tmp_path / "ws"
    p = _file(ws, "work/chart.cjs")
    _file(ws, "work/chart.json")
    got = _made(ws, "apply_patch Add File: work/chart.cjs; node work/chart.cjs > work/chart.json", written=[p])
    assert list(got) == ["work/chart.json"]


def test_a_copy_of_an_older_file_and_an_apps_page_are_not_made(tmp_path):
    ws = tmp_path / "ws"
    _file(ws, "src/data.json", '{"a": 1}', at=BEFORE)
    _file(ws, "dest/data.json", '{"a": 1}')                      # cp src/data.json dest/data.json
    _file(ws, "dest/fresh.json", '{"a": 2}')
    _file(ws, "app/index.html", '<script type="module" src="/assets/main.js"></script>')
    _file(ws, "old/report.pdf", "%PDF same", at=BEFORE)
    _file(ws, "new/report.pdf", "%PDF same")                     # a document: never a copy check (plugin)
    got = _made(ws, "cp src/data.json dest/data.json; dest/fresh.json; vite build app/index.html; report.pdf")
    assert sorted(got) == ["dest/fresh.json", "new/report.pdf"]


@pytest.mark.parametrize("rel", [
    "node_modules/pkg/index.js", "web/dist/app.js", "out/x.json", ".cache/x.json", "work/.env", "orbital/notes.json",
    ".codex/out.json", "AGENTS.md", "uploads/photo.json",
    # the formats the page never draws (media, fonts, binaries, logs): never candidates, so they
    # cannot fill a session's MAX_MADE either
    "film/f000234.jpg", "work/shot.png", "work/voice.wav", "work/Inter.woff2", "work/out.zip", "work/run.log",
])
def test_the_folders_the_page_never_draws_are_not_walked(tmp_path, rel):
    ws = tmp_path / "ws"
    _file(ws, rel)
    assert _made(ws, f"wrote {rel} ({os.path.basename(rel)})") == {}


def test_another_repository_a_virtual_environment_and_a_staged_home_are_not_walked(tmp_path):
    ws = tmp_path / "ws"
    _file(ws, "vendored/.git/HEAD", "ref")
    _file(ws, "vendored/lib/x.json")
    _file(ws, "pyenv/pyvenv.cfg", "home")
    _file(ws, "pyenv/lib/y.json")
    _file(ws, "fixtures/home/.claude/projects/p/s.jsonl", "{}")
    _file(ws, "fixtures/home/z.json")
    _file(ws, "work/kept.json")
    assert list(_made(ws, "lib/x.json lib/y.json home/z.json work/kept.json")) == ["work/kept.json"]


def test_a_folder_unchanged_since_before_the_session_is_not_opened(tmp_path):
    ws = tmp_path / "ws"
    _file(ws, "work/a.json")
    os.utime(os.path.join(str(ws), "work"), (BEFORE, BEFORE))
    # a file born in it during the session would have moved the folder's time
    assert _made(ws, "work/a.json") == {}
    cm._birth_known = False         # no birth time: every folder is opened
    assert list(_made(ws, "work/a.json")) == ["work/a.json"]


def test_nothing_without_a_folder_a_window_or_readable_files(tmp_path):
    ws = tmp_path / "ws"
    _file(ws, "work/a.json")
    root = (os.path.normpath(str(ws)),)
    assert cm.made_by_commands(roots=(), start=START, end=END, written=(), chunks=lambda: iter([b"work/a.json"]),
                               disk=cm.Disk()) == {}
    assert cm.made_by_commands(roots=root, start=None, end=END, written=(), chunks=lambda: iter([b"work/a.json"]),
                               disk=cm.Disk()) == {}
    assert cm.made_by_commands(roots=root, start=START, end=END, written=(), chunks=lambda: None,
                               disk=cm.Disk()) == {}
    # a container folder is never a session's folder
    env = _env(tmp_path)
    assert cm.roots_of(str(tmp_path), env) == ()
    assert cm.roots_of(os.path.join(str(tmp_path), "Documents"), env) == ()
    assert cm.roots_of(str(ws), env) == (os.path.normpath(str(ws)),)
    assert cm.transcript_files("pi", "/x/s.jsonl") is None


def test_the_quick_matcher_gives_the_plain_answer():
    """``named`` reads backwards from each place a name is; the answer is the
    plugin's (every form looked for in every piece), pieces split anywhere."""
    def plain(needles, pieces):
        found, tail, first = set(), b"", True
        for n, cur in enumerate(pieces):
            buf, last = tail + cur, n == len(pieces) - 1
            for k, needle in needles.items():
                for f in cm._forms(needle):
                    i = buf.find(f)
                    while i >= 0:
                        j = i + len(f)
                        if (first or i >= 2) and (last or j + 2 <= len(buf)) and cm._bounded(buf, i, j, f[0] >= 0x80):
                            found.add(k)
                        i = buf.find(f, i + 1)
            tail, first = buf[-64:], False
        return found
    needles = {"a": "work/out.json", "b": "out.json", "c": "BP.pdf", "d": "src/index.ts", "e": "x/报告 v2.md",
               "f": "c+242ms.png", "g": "a+b/c.txt"}
    texts = [b'\\nwork/out.json..next', b"x+src/index.ts", b"src\\\\index.ts", b"Orbital-BP.pdf", b"\xe6\x8a\xa5BP.pdf",
             b"x/\xe6\x8a\xa5\xe5\x91\x8a v2.md", b"run c+242ms.png", b"a+b/c.txt", b"mysrc/index.ts", b"out.jsonx"]
    for t in texts:
        for cut in range(len(t) + 1):
            pieces = [p for p in (t[:cut], t[cut:]) if p] or [b""]
            assert cm.named(needles, iter(pieces)) == plain(needles, pieces), (t, cut)


# -- the transcripts: Codex and Claude Code, through the scanner ----------------------------------------


def _jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _codex_rows(cwd, *, nid="019a-cmd"):
    def at(m):
        return f"2026-10-07T12:{m:02d}:00Z"
    return [
        {"type": "session_meta", "timestamp": at(27), "payload": {"id": nid, "cwd": cwd, "originator": "codex_cli_rs",
                                                                  "timestamp": at(27)}},
        {"type": "response_item", "timestamp": at(28), "payload": {"type": "message", "role": "user",
                                                                   "content": [{"type": "input_text", "text": "chart"}]}},
        {"type": "response_item", "timestamp": at(30), "payload": {"type": "custom_tool_call", "name": "apply_patch",
                                                                   "input": "*** Begin Patch\n*** Add File: work/chart.cjs\n+x\n*** End Patch"}},
        {"type": "response_item", "timestamp": at(36), "payload": {"type": "function_call", "name": "exec_command",
                                                                   "arguments": json.dumps({"cmd": "node work/chart.cjs > work/male-chart.json"})}},
        {"type": "response_item", "timestamp": at(50), "payload": {"type": "message", "role": "assistant",
                                                                   "content": [{"type": "output_text", "text": "done"}]}},
        {"type": "event_msg", "timestamp": at(51), "payload": {"type": "task_complete"}},
    ]


def _claude_rows(cwd, *, sid="c-cmd"):
    def row(kind, m, content):
        r = {"type": kind, "sessionId": sid, "cwd": cwd, "timestamp": f"2026-10-07T12:{m:02d}:00Z", "entrypoint": "cli",
             "message": {"role": kind, "content": content}}
        if kind == "assistant":
            r["message"]["model"] = "claude-x"
        return r
    return [
        row("user", 28, "make the data"),
        row("assistant", 30, [{"type": "tool_use", "id": "t1", "name": "Bash",
                               "input": {"command": "python gen.py > gen/data.json"}}]),
        row("user", 31, [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]),
        row("assistant", 50, [{"type": "text", "text": "done"}]),
    ]


def _scanner(tmp_path, home):
    return h.HistoryScanner(str(tmp_path / "data"), home=str(home), env=_env(home), commands_made=True)


def test_codex_a_command_s_file_is_made_and_the_patched_one_stays_a_create(tmp_path, monkeypatch):
    from agent_os.onboarding.sources import codex
    monkeypatch.delenv("ORBITAL_CODEX_HOME", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    home = tmp_path / "home"
    ws = home / "proj"
    _file(ws, "work/chart.cjs")
    _file(ws, "work/male-chart.json")
    _jsonl(str(home / ".codex" / "sessions" / "2026" / "10" / "07" / "rollout-1.jsonl"), _codex_rows(str(ws)))
    sc = h.HistoryScanner(str(tmp_path / "data"), home=str(home), sources=[codex.SOURCE], env=_env(home),
                          commands_made=True)
    [s] = sc.collect()
    assert s.made == {} and list(s.creates) == [os.path.join(str(ws), "work", "chart.cjs")]
    assert sc.find_made(settle=0) == 1
    [s] = sc.collect()
    assert list(s.made) == [os.path.join(str(ws), "work", "male-chart.json")]


def test_codex_compressed_rollouts_are_read(tmp_path):
    zstandard = pytest.importorskip("zstandard")
    home = tmp_path / "home"
    ws = home / "proj"
    _file(ws, "work/male-chart.json")
    raw = "".join(json.dumps(r) + "\n" for r in _codex_rows(str(ws))).encode()
    path = home / ".codex" / "sessions" / "rollout-1.jsonl.zst"
    os.makedirs(path.parent)
    path.write_bytes(zstandard.ZstdCompressor().compress(raw))
    s = HistorySession(agent="codex", native_id="019a-cmd", path=str(path), cwd=str(ws), started_at=START, ended_at=END)
    assert list(cm.of_session(s, _env(home), cm.Disk())) == [os.path.join(str(ws), "work", "male-chart.json")]


def test_claude_code_a_bash_command_and_a_sub_agent_s_command(tmp_path):
    from agent_os.onboarding.sources import claude_code
    home = tmp_path / "home"
    ws = home / "proj"
    _file(ws, "gen/data.json")
    _file(ws, "gen/sub.txt")
    _file(ws, "gen/unnamed.txt")
    t = _jsonl(str(home / ".claude" / "projects" / "-proj" / "c-cmd.jsonl"), _claude_rows(str(ws)))
    _jsonl(os.path.join(t[:-len(".jsonl")], "subagents", "agent-1.jsonl"),
           [{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash",
                                                           "input": {"command": "wc -l > gen/sub.txt"}}]}}])
    sc = h.HistoryScanner(str(tmp_path / "data"), home=str(home), sources=[claude_code.SOURCE], env=_env(home),
                          commands_made=True)
    sc.collect()
    sc.find_made(settle=0)
    [s] = sc.collect()
    assert sorted(os.path.relpath(p, str(ws)) for p in s.made) == [os.path.join("gen", "data.json"),
                                                                  os.path.join("gen", "sub.txt")]


def test_the_background_pass_reads_in_small_pieces_with_pauses_and_finds_the_same(tmp_path, monkeypatch):
    """The pass is pure Python in a thread of the daemon: it shares the
    interpreter lock with the event loop. The scanner's pass reads the
    transcripts in small pieces and sleeps between them (``paced``), so a
    request never waits behind a long piece; the answer is the same, names
    that straddle two pieces included."""
    home = tmp_path / "home"
    ws = home / "proj"
    _file(ws, "work/male-chart.json")
    _file(ws, "work/female-chart.json")
    rollout = _jsonl(str(home / "r" / "rollout-1.jsonl"), _codex_rows(str(ws)) + [
        {"type": "response_item", "timestamp": "2026-10-07T12:55:00Z", "payload": {
            "type": "function_call", "name": "exec_command", "arguments": json.dumps({"cmd": "> work/female-chart.json"})}}])
    s = HistorySession(agent="codex", native_id="019a-cmd", path=rollout, cwd=str(ws), started_at=START, ended_at=END)
    plain = cm.of_session(s, _env(home), cm.Disk())
    assert len(plain) == 2
    pauses = []
    monkeypatch.setattr(cm, "_sleep", pauses.append)
    for piece in (7, 64, 1000):
        monkeypatch.setattr(cm, "PACE_CHUNK", piece)
        pauses.clear()
        assert cm.of_session(s, _env(home), cm.Disk(), paced=True) == plain
        assert len(pauses) >= os.path.getsize(rollout) // piece - 1 and set(pauses) == {cm.PACE_PAUSE}
    assert cm.PACE_CHUNK < cm.CHUNK and 0 < cm.PACE_PAUSE <= 0.01
    # the scanner's pass is the paced one
    asked = []
    real = cm.of_session
    monkeypatch.setattr(cm, "of_session", lambda s, env, disk, **k: asked.append(k) or real(s, env, disk, **k))
    sc = h.HistoryScanner(str(tmp_path / "data"), home=str(home), sources=[_Counting(rollout)], env=_env(home),
                          commands_made=True)
    sc.find_made_later = lambda: None
    sc.collect()
    assert sc.find_made(settle=0) == 1 and asked == [{"paced": True}]


class _Counting:
    agent = "codex"

    def __init__(self, path):
        self.path = path

    def session_files(self, home):
        return [self.path]

    def read(self, path):
        from agent_os.onboarding.sources import codex
        return codex.SOURCE.read(path)


def test_the_answer_is_cached_with_the_session_and_found_again_only_when_it_changes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    ws = home / "proj"
    _file(ws, "work/male-chart.json")
    rollout = _jsonl(str(home / "r" / "rollout-1.jsonl"), _codex_rows(str(ws)))
    calls = []
    real = cm.of_session
    monkeypatch.setattr(cm, "of_session", lambda s, env, disk, **k: calls.append(s.path) or real(s, env, disk, **k))
    sc = h.HistoryScanner(str(tmp_path / "data"), home=str(home), sources=[_Counting(rollout)], env=_env(home),
                          commands_made=True)
    sc.collect()
    sc.find_made(settle=0)
    assert len(calls) == 1
    assert sc.find_made(settle=0) == 0 and len(calls) == 1          # nothing due
    # a new scanner over the same data dir: read from the cache, nothing found again
    sc2 = h.HistoryScanner(str(tmp_path / "data"), home=str(home), sources=[_Counting(rollout)], env=_env(home),
                           commands_made=True)
    [s] = sc2.collect()
    assert list(s.made) == [os.path.join(str(ws), "work", "male-chart.json")]
    assert sc2.find_made(settle=0) == 0 and len(calls) == 1
    # the session goes on: what it made before holds until the pass looks again
    _file(ws, "work/female-chart.json")
    _jsonl(rollout, _codex_rows(str(ws)) + [
        {"type": "response_item", "timestamp": "2026-10-07T12:55:00Z", "payload": {
            "type": "function_call", "name": "exec_command", "arguments": json.dumps({"cmd": "> work/female-chart.json"})}}])
    [s] = sc2.collect()
    assert list(s.made) == [os.path.join(str(ws), "work", "male-chart.json")]
    # still running (changed just now): left for later
    assert sc2.find_made() == 0
    assert sc2.find_made(settle=0) == 1 and len(calls) == 2
    [s] = sc2.collect()
    assert sorted(os.path.basename(p) for p in s.made) == ["female-chart.json", "male-chart.json"]


def test_off_by_default_and_never_before_the_scan_is_ready(tmp_path):
    home = tmp_path / "home"
    ws = home / "proj"
    _file(ws, "work/male-chart.json")
    rollout = _jsonl(str(home / "r" / "rollout-1.jsonl"), _codex_rows(str(ws)))
    plain = h.HistoryScanner(None, home=str(home), sources=[_Counting(rollout)], env=_env(home))
    assert plain.wait(10)
    [s] = plain.collect()
    assert s.made == {}
    # the app's scanner: the scan is ready first, then its own pass runs (the
    # session here is older than the settle time)
    os.utime(rollout, (time.time() - 3600,) * 2)
    sc = h.HistoryScanner(None, home=str(home), sources=[_Counting(rollout)], env=_env(home), commands_made=True)
    assert sc.wait(10)
    sc._thread.join(10)
    [s] = sc.collect()
    assert list(s.made) == [os.path.join(str(ws), "work", "male-chart.json")]


# -- the page --------------------------------------------------------------------------------------------


def _entry(sid, **kw):
    e = {"session_id": sid, "session_uuid": sid, "last_activity_at": "2026-11-26T10:00:00+00:00",
         "pinned_target": None, "trigger_type": None, "origin": None, "name": sid}
    e.update(kw)
    return e


def _imp(agent, nid):
    return _entry(f"imp_{agent}_{nid}", imported={"agent": agent, "native_id": nid})


def _mem(ws):
    return {"exists": False, "loads": 0, "files": [memory.read_file(ws, k) for k in memory.FILES]}


def _build(ws, *, entries, native_written=None, native_made=None, versions=(), found=None):
    os.makedirs(ws, exist_ok=True)
    return page.build(workspace=ws, entries=entries, ledger={}, native={}, native_paths={},
                      native_written=native_written or {}, versions=list(versions), mem=_mem(ws), unfinished={},
                      today="2026-11-29", found=found, native_made=native_made)


B1 = "2026-10-07T12:37:37+00:00"


def test_a_commands_file_is_drawn_credited_and_counted(tmp_path):
    ws = str(tmp_path / "ws")
    _file(ws, "work/male-chart.json")
    _file(ws, "work/report.pdf")
    entries = [_imp("codex", "a")]
    out = _build(ws, entries=entries,
                 native_written={"imp_codex_a": {"work/chart.cjs": (1, True)}},
                 native_made={"imp_codex_a": {"work/male-chart.json": B1, "work/report.pdf": B1,
                                              "node_modules/x/y.js": B1, ".cache/z.json": B1, "../out.json": B1,
                                              "work/frame.png": B1, "work/run.log": B1}},
                 found={"work/report.pdf": "2026-10-07T12:37:37+00:00"})
    arts = {a["rel"]: a for a in out["artifacts"]}
    # the folders the page never draws stay out, and the PDF is not also the folder's own
    assert set(arts) == {"work/chart.cjs", "work/male-chart.json", "work/report.pdf"}
    m = arts["work/male-chart.json"]
    assert m["agents"] == {"codex": 1} and m["document"] is False and m["exists"] is True
    assert m["lineage"] == [{"session": "imp_codex_a", "agents": {"codex": 1}, "at": B1, "edits": 1, "created": True}]
    assert m["first_at"] == m["at"] == B1
    assert arts["work/report.pdf"]["document"] is True and arts["work/report.pdf"]["agents"] == {"codex": 1}
    [s] = out["sessions"]
    assert s["artifacts"] == 3
    assert out["by_agent"]["codex"]["artifacts"] == 3 and out["by_agent"]["codex"]["edits"] == 3


def test_a_recorded_creation_beats_a_found_one_and_its_own_write_is_not_counted_twice(tmp_path):
    ws = str(tmp_path / "ws")
    v = {"path": "work/a.json", "ts": "2026-11-25T10:00:00+00:00", "kind": "create",
         "sessions": [{"session_id": "s1", "agents": ["orbital"]}], "user": False, "orbital": False}
    out = _build(ws, entries=[_entry("s1"), _imp("codex", "a")], versions=[v],
                 native_written={"imp_codex_a": {"work/b.json": (2, False)}},
                 native_made={"imp_codex_a": {"work/a.json": B1, "work/b.json": B1, "work/c.json": B1}})
    arts = {a["rel"]: a for a in out["artifacts"]}
    assert arts["work/a.json"]["agents"] == {"orbital": 1}
    assert arts["work/b.json"]["edits"] == 2
    assert arts["work/c.json"]["agents"] == {"codex": 1}


def test_the_cap_puts_commands_documents_with_the_agents_and_every_document_first(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "MAX_ARTIFACTS", 3)
    ws = str(tmp_path / "ws")
    made = {f"work/c{i}.json": f"2026-10-07T12:{10 + i:02d}:00+00:00" for i in range(4)}
    made["work/plan.pdf"] = "2026-10-07T12:00:00+00:00"
    out = _build(ws, entries=[_imp("codex", "a")], native_made={"imp_codex_a": made},
                 found={"loose.md": "2026-11-28T00:00:00+00:00"})
    # the agent's document, the folder's own document, then the newest file that is not one
    assert [a["rel"] for a in out["artifacts"]] == ["work/c3.json", "work/plan.pdf", "loose.md"]
    assert out["artifacts_left_out"] == 3
    assert out["by_agent"]["codex"]["artifacts"] == 5 and out["sessions"][0]["artifacts"] == 5


class _FakeScanner:
    def __init__(self, sessions):
        self._sessions = sessions

    def collect(self):
        return list(self._sessions)


def _hs(agent, nid, ws, *, made=(), creates=(), edits=()):
    j = lambda rel: os.path.join(ws, *rel.split("/"))      # noqa: E731
    return HistorySession(agent=agent, native_id=nid, path=f"/h/{nid}.jsonl", cwd=ws,
                          made={j(r): B1 for r in made}, creates={j(r): 1 for r in creates},
                          edits={j(r): 1 for r in edits})


def test_no_guessing_when_another_session_claims_the_file(tmp_path):
    ws = os.path.normpath(str(tmp_path / "ws"))
    sessions = [
        _hs("codex", "a", ws, made=["work/mine.json", "work/both.json", "work/tooled.json", "work/edited.json"]),
        # another session, imported or not, whose commands also name the newborn file
        _hs("claude-code", "b", ws, made=["work/both.json"]),
        # another session's write tool created one; a third only edited one later
        _hs("codex", "c", ws, creates=["work/tooled.json"], edits=["work/edited.json"]),
        # the same session read twice (one id, two files) is still one claimant
        _hs("codex", "a", ws, made=["work/mine.json"]),
        _hs("codex", "z", "/elsewhere", made=["/elsewhere/x.json"]),
    ]
    written, made = page._native_written({}, ws, _FakeScanner(sessions), {"imp_codex_a": {}, "imp_codex_c": {}})
    assert made == {"imp_codex_a": {"work/mine.json": B1, "work/edited.json": B1}}
    assert written == {"imp_codex_c": {"work/tooled.json": (1, True), "work/edited.json": (1, False)}}


def test_project_context_draws_them_end_to_end(tmp_path, monkeypatch):
    from agent_os.onboarding import session_import
    monkeypatch.setattr(session_import, "list_native_sessions", lambda *a, **k: [])   # never the real history
    ws = os.path.normpath(str(tmp_path / "ws"))
    _file(ws, "work/male-chart.json")
    _file(ws, "work/relationship-months.cjs")
    _file(ws, "notes/old.md")
    project = {"project_id": "p1", "name": "P", "workspace": ws}
    entries = [_imp("codex", "a")]
    scanner = _FakeScanner([_hs("codex", "a", ws, made=["work/male-chart.json", "notes/old.md"],
                                creates=["work/relationship-months.cjs"])])
    out = page.project_context(project, entries, scanner=scanner, left_off=None)
    arts = {a["rel"]: (a["agents"], a["document"], a["exists"]) for a in out["artifacts"]}
    assert arts == {"work/male-chart.json": ({"codex": 1}, False, True),
                    "work/relationship-months.cjs": ({"codex": 1}, False, True),
                    "notes/old.md": ({"codex": 1}, True, True)}
    assert out["sessions"][0]["artifacts"] == 3


class _Many(_Counting):
    def __init__(self, paths):
        self.paths = paths        # the caller's list: a session appended to it appears

    def session_files(self, home):
        return list(self.paths)


def _scope_rig(tmp_path, monkeypatch):
    """A project folder ``top/proj`` and four Codex sessions: one ran in it,
    one below it, one above it, one in another folder."""
    home = tmp_path / "home"
    ws = home / "top" / "proj"
    side = home / "side"
    for root in (ws, side):
        _file(root, "work/male-chart.json")
    rolls = {nid: _jsonl(str(home / "r" / f"rollout-{nid}.jsonl"), _codex_rows(str(cwd), nid=nid))
             for nid, cwd in (("s-in", ws), ("s-below", ws / "work"), ("s-above", home / "top"), ("s-side", side))}
    read = []
    real = cm.of_session
    monkeypatch.setattr(cm, "of_session", lambda s, env, disk, **k: read.append(s.native_id) or real(s, env, disk, **k))
    opened = []
    real_chunks = cm.file_chunks
    monkeypatch.setattr(cm, "file_chunks", lambda paths, **k: opened.extend(paths) or real_chunks(paths, **k))
    return home, ws, side, rolls, read, opened


def test_only_sessions_imported_into_a_project_are_looked_at(tmp_path, monkeypatch):
    """The page credits only imported sessions (``session_import.imported_pairs``):
    the pass reads no other, not even one that ran in, above or below a
    project folder without being imported (an Orbital worker thread there)."""
    home, ws, side, rolls, read, opened = _scope_rig(tmp_path, monkeypatch)
    pairs = [("codex", "s-in"), ("codex", "s-side")]
    sc = h.HistoryScanner(str(tmp_path / "data"), home=str(home), sources=[_Many(list(rolls.values()))], env=_env(home),
                          commands_made=True, made_scope=lambda: pairs)
    sc.collect()
    assert sc.find_made(settle=0) == 2
    assert sorted(read) == ["s-in", "s-side"]
    assert sorted(opened) == sorted([rolls["s-in"], rolls["s-side"]])       # the others' transcripts never opened
    made = {s.native_id: sorted(s.made) for s in sc.collect()}
    assert made["s-in"] == [os.path.join(str(ws), "work", "male-chart.json")]
    assert made["s-side"] == [os.path.join(str(side), "work", "male-chart.json")]
    assert made["s-below"] == [] and made["s-above"] == []
    # the session below the folder is imported later (a group project made
    # of it): the next pass reads it, and only it
    pairs.append(("codex", "s-below"))
    read.clear()
    assert sc.find_made(settle=0) == 1 and read == ["s-below"]
    # the one above is never read while it is imported nowhere
    assert sc.find_made(settle=0) == 0 and read == ["s-below"]
    assert sc._in_scope({"agent": "codex", "native_id": "s-in"}, frozenset(pairs))
    assert not sc._in_scope({"agent": "claude-code", "native_id": "s-in"}, frozenset(pairs))   # the agent counts
    assert not sc._in_scope(None, frozenset(pairs))
    assert sc._in_scope({"agent": "codex", "native_id": "x"}, None)       # no scope: every session


def test_a_session_newly_imported_starts_the_pass_and_another_does_not(tmp_path, monkeypatch):
    """A session that runs in a project folder is imported by being there
    (the session list lists it): the next read of the history (a page
    build, the left-off card) starts the pass in the background, and the
    pass asks the projects. The read itself never lists the projects (that
    is seconds cold, and the page build waits on the read): it goes by what
    the last pass found imported, and by what is new or changed. An
    unchanged session imported nowhere starts nothing."""
    home, ws, side, rolls, read, _opened = _scope_rig(tmp_path, monkeypatch)
    paths = [rolls["s-above"]]
    pairs = []
    asked = []
    sc = h.HistoryScanner(str(tmp_path / "data"), home=str(home), sources=[_Many(paths)], env=_env(home),
                          commands_made=True, made_scope=lambda: asked.append(1) or pairs)
    started = []
    real_later = sc.find_made_later
    sc.find_made_later = lambda: started.append(1)
    sc.collect()
    assert started == [1] and asked == []        # nothing known yet: the pass decides
    assert sc.find_made(settle=0) == 0 and asked == [1]
    started.clear()
    sc.collect()
    assert started == [] and asked == [1]        # unchanged, imported nowhere: nothing
    paths.append(rolls["s-in"])                  # a session runs in the project folder:
    pairs.append(("codex", "s-in"))              # the session list lists it
    sc.collect()
    assert started == [1] and asked == [1]       # new: the pass looks (the read asked no project)
    assert sc.find_made(settle=0) == 1 and read == ["s-in"]
    started.clear()
    sc.collect()
    assert started == []                         # done: nothing due that is imported
    # still due because it was still running: each read starts the pass again
    _jsonl(rolls["s-in"], _codex_rows(str(ws), nid="s-in") + _codex_rows(str(ws), nid="s-in")[-1:])
    sc.collect()
    assert sc.find_made() == 0                   # changed just now: left for later
    started.clear()
    sc.collect()
    assert started == [1]                        # imported and due: again
    # while the first scan runs, its own pass follows it instead
    started.clear()
    sc._thread = object()
    sc.collect()
    assert started == []
    sc.find_made_later = real_later


def test_the_app_s_scope_is_what_its_projects_import(monkeypatch):
    """Each non-scratch project's imported sessions (its folder and its
    group members, ``imported_pairs``); the scratch project is not asked."""
    from agent_os.api.routes import onboarding as ob
    from agent_os.onboarding import session_import as si

    class _Store:
        def list_projects(self):
            return [{"workspace": "/w/a", "imported_sessions": [{"agent": "codex", "native_id": "n1"}]},
                    {"workspace": "/w/scratch", "is_scratch": True},
                    {"workspace": "/w/b"}, {"workspace": None}, "junk"]

    asked = []
    monkeypatch.setattr(si, "imported_pairs",
                        lambda ws, members=None: asked.append((ws, members)) or {("codex", ws[-1])})
    monkeypatch.setattr(ob, "_project_store", _Store())
    assert sorted(ob._made_scope()) == [("codex", "a"), ("codex", "b")]
    assert asked == [("/w/a", [{"agent": "codex", "native_id": "n1"}]), ("/w/b", None)]
    monkeypatch.setattr(ob, "_project_store", None)
    assert ob._made_scope() == []
