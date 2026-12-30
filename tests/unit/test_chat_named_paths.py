# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The rule behind outside-project chat links (2026-12-16).

The daemon serves, confirms or reveals a path outside the project only when
the chat session itself names it: the agent's rows in the session JSONL and
the rows its workers wrote for THAT session. These tests pin what "names"
means: spelling (``~``, ``normpath``, real paths, Windows), the exact
relative join beside a named folder, and which rows count.
"""
import json
import ntpath
import os

import pytest

from agent_os.api import chat_named_paths as cnp


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------

class TestExtract:
    def test_backticked_absolute_and_home(self):
        a, r = cnp.extract("Saved to `/tmp/cred-smoke/suite.log` and `~/run/x.html`.")
        assert "/tmp/cred-smoke/suite.log" in a
        assert "~/run/x.html" in a

    def test_bare_tokens_strip_sentence_punctuation_and_line(self):
        a, _ = cnp.extract("See /tmp/a/b.py:12, then ~/Desktop/out/.")
        assert "/tmp/a/b.py" in a
        assert "~/Desktop/out/" in a or "~/Desktop/out" in a

    def test_span_with_spaces_is_one_candidate(self):
        a, r = cnp.extract("Open `/Users/k/My Notes/plan v2.md` now")
        assert "/Users/k/My Notes/plan v2.md" in a

    def test_markdown_links_percent_and_angle(self):
        a, r = cnp.extract("[a](/Users/k/My%20Notes/a.md) [b](</Users/k/My Notes/b.md>) [c](shots/1.png)")
        assert "/Users/k/My Notes/a.md" in a
        assert "/Users/k/My Notes/b.md" in a
        assert "shots/1.png" in r

    def test_relative_spans_only_from_code_and_links(self):
        _, r = cnp.extract("plain shots/2.png and `shots/1-row.png` and `./调研/报告.md:3`")
        assert "shots/1-row.png" in r
        assert "调研/报告.md" in r
        assert "shots/2.png" not in r

    def test_relative_climb_is_never_a_name(self):
        _, r = cnp.extract("`../secret.txt` `a/../../b`")
        assert r == set()

    def test_chinese_absolute(self):
        a, _ = cnp.extract("报告在 `/Users/k/调研/报告.md`。")
        assert "/Users/k/调研/报告.md" in a

    def test_windows_spellings(self):
        a, _ = cnp.extract(r"Wrote `C:\Users\k\out\log.txt` and D:/data/x.csv")
        assert r"C:\Users\k\out\log.txt" in a
        assert "D:/data/x.csv" in a


# ---------------------------------------------------------------------------
# NamedPaths.allows (posix)
# ---------------------------------------------------------------------------

@pytest.fixture
def outside(tmp_path):
    root = tmp_path / "outside"
    (root / "shots").mkdir(parents=True)
    (root / "shots" / "1-row.png").write_bytes(b"png")
    (root / "prototype.html").write_text("<p>x</p>", encoding="utf-8")
    (root / "secret.txt").write_text("s", encoding="utf-8")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "key").write_text("k", encoding="utf-8")
    return root


class TestAllows:
    def test_named_file(self, outside):
        f = str(outside / "prototype.html")
        named = cnp.NamedPaths({f}, set())
        assert named.allows(f) == f

    def test_unnamed_file(self, outside):
        named = cnp.NamedPaths({str(outside / "prototype.html")}, set())
        assert named.allows(str(outside / "secret.txt")) is None

    def test_prefix_of_a_named_path_is_not_named(self, outside):
        named = cnp.NamedPaths({str(outside / "secret.txt.pub")}, set())
        assert named.allows(str(outside / "secret.txt")) is None

    def test_dotdot_is_normalized_before_comparing(self, outside):
        named = cnp.NamedPaths({str(outside / "shots")}, {"x"})
        assert named.allows(str(outside / "shots" / ".." / "secret.txt")) is None
        named2 = cnp.NamedPaths({str(outside / "secret.txt")}, set())
        assert named2.allows(str(outside / "shots" / ".." / "secret.txt")) == str(outside / "secret.txt")

    def test_trailing_separator(self, outside):
        named = cnp.NamedPaths({str(outside / "shots") + "/"}, set())
        assert named.allows(str(outside / "shots")) == str(outside / "shots")

    def test_home_expansion_on_the_daemon(self, outside, tmp_path):
        named = cnp.NamedPaths({"~/outside/prototype.html"}, set(), home=str(tmp_path))
        assert named.allows(str(outside / "prototype.html")) == str(outside / "prototype.html")
        assert named.allows("~/outside/prototype.html") == str(outside / "prototype.html")

    def test_relative_name_beside_a_named_folder(self, outside):
        named = cnp.NamedPaths({str(outside) + "/"}, {"shots/1-row.png", "prototype.html"})
        assert named.allows(str(outside / "shots" / "1-row.png")) == str(outside / "shots" / "1-row.png")
        assert named.allows(str(outside / "prototype.html")) == str(outside / "prototype.html")

    def test_folder_does_not_name_everything_under_it(self, outside):
        named = cnp.NamedPaths({str(outside)}, {"prototype.html"})
        assert named.allows(str(outside / "secret.txt")) is None
        assert named.allows(str(outside / "shots" / "1-row.png")) is None

    def test_relative_join_through_a_symlink_out_is_refused(self, outside, tmp_path):
        os.symlink(tmp_path / "elsewhere" / "key", outside / "link.txt")
        named = cnp.NamedPaths({str(outside)}, {"link.txt"})
        assert named.allows(str(outside / "link.txt")) is None

    def test_relative_join_needs_the_folder_to_be_a_folder(self, outside):
        named = cnp.NamedPaths({str(outside / "prototype.html")}, {"x.png"})
        assert named.allows(str(outside / "prototype.html" / "x.png")) is None

    def test_real_path_spelling_matches(self, outside, tmp_path):
        alias = tmp_path / "alias"
        os.symlink(outside, alias)
        named = cnp.NamedPaths({str(alias / "prototype.html")}, set())
        assert named.allows(str(outside / "prototype.html")) == str(outside / "prototype.html")

    def test_symlink_named_target_not_named(self, outside, tmp_path):
        # Naming a link names the file it points at (same real file) but
        # naming one file never names another.
        os.symlink(tmp_path / "elsewhere" / "key", outside / "k.lnk")
        named = cnp.NamedPaths({str(outside / "prototype.html")}, set())
        assert named.allows(str(outside / "k.lnk")) is None

    def test_relative_input_is_never_allowed(self, outside):
        named = cnp.NamedPaths({str(outside / "prototype.html")}, {"prototype.html"})
        assert named.allows("prototype.html") is None


# ---------------------------------------------------------------------------
# Windows spellings (by construction: ntpath, no live Windows)
# ---------------------------------------------------------------------------

class TestWindows:
    def _named(self, absolute, relative=()):
        return cnp.NamedPaths(set(absolute), set(relative), mod=ntpath,
                              home=r"C:\Users\k", realpath=lambda p: p)

    def test_drive_path_case_and_slashes(self):
        named = self._named([r"C:\Users\k\out\log.txt"])
        assert named.allows("c:/users/k/out/log.txt") == r"c:\users\k\out\log.txt"
        assert named.allows(r"C:\Users\k\out\other.txt") is None

    def test_home(self):
        named = self._named([r"~\run\x.html"])
        assert named.allows(r"C:\Users\k\run\x.html") == r"C:\Users\k\run\x.html"
        assert named.allows("~/run/x.html") == r"C:\Users\k\run\x.html"

    def test_unc_and_device_refused(self):
        named = self._named([r"\\host\share\x.txt", r"\\?\C:\x.txt"])
        assert named.allows(r"\\host\share\x.txt") is None
        assert named.allows(r"\\?\C:\x.txt") is None

    def test_drive_relative_refused(self):
        assert cnp.expand(r"\Windows\x.txt", mod=ntpath, home=r"C:\Users\k") is None
        assert cnp.expand("/Windows/x.txt", mod=ntpath, home=r"C:\Users\k") is None

    def test_line_suffix_does_not_eat_the_drive(self):
        a, _ = cnp.extract(r"`C:\x\y.py:12`")
        assert r"C:\x\y.py" in a


# ---------------------------------------------------------------------------
# Which rows of a session name things
# ---------------------------------------------------------------------------

def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


@pytest.fixture
def project(tmp_path):
    ws = tmp_path / "ws"
    (ws / "orbital" / "sessions").mkdir(parents=True)
    return ws


@pytest.fixture
def p(tmp_path):
    """An absolute path on THIS host outside the project (``/…/out/a/x`` on
    macOS, ``C:\\…\\out\\a\\x`` on Windows). A literal ``/tmp/…`` is not a
    location on Windows (drive-relative, refused by design: see
    ``TestWindows.test_drive_relative_refused``), so these rows must be
    spelled the way the host spells an absolute path."""
    def make(*parts):
        return str(tmp_path.joinpath("out", *parts))
    return make


class TestSessionRows:
    def _session(self, project, rows, stem="sess_a"):
        _write(project / "orbital" / "sessions" / f"{stem}.jsonl", rows)

    def test_agent_rows_name_user_and_tool_rows_do_not(self, project, p):
        user, tool, system, agent = (p("u", "user.txt"), p("t", "tool.txt"),
                                     p("s", "system.txt"), p("a", "agent.txt"))
        self._session(project, [
            {"role": "user", "content": f"read `{user}`"},
            {"role": "tool", "content": json.dumps({"path": tool})},
            {"role": "system", "content": system},
            {"role": "assistant", "content": f"Done: `{agent}`"},
        ])
        named = cnp.NamedPathCache().named(str(project), "sess_a")
        assert named.allows(agent) == agent
        for other in (user, tool, system):
            assert named.allows(other) is None, other

    def test_agent_tool_call_arguments_name(self, project, p):
        f = p("ask", "a.md")
        self._session(project, [{"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "ask", "arguments": json.dumps({"detail": f"See `{f}`"})}}]}])
        assert cnp.NamedPathCache().named(str(project), "sess_a").allows(f) == f

    def test_worker_rows_of_this_session_only(self, project, p):
        mine, theirs, loose = p("w", "mine.txt"), p("w", "theirs.txt"), p("w", "loose.txt")
        transcript = project / "orbital" / "sub_agents" / "codex" / "t1.jsonl"
        _write(transcript, [
            {"content": f"wrote {mine}", "dispatch_id": "sess_a:1111", "chunk_type": "response"},
            {"content": f"wrote {theirs}", "dispatch_id": "sess_b:2222", "chunk_type": "response"},
            {"content": f"wrote {loose}", "chunk_type": "response"},
        ])
        self._session(project, [{"role": "system", "content": "[Sub-agent] Message sent to codex",
                                 "_meta": {"dispatch_id": "sess_a:1111", "transcript_path": str(transcript),
                                           "handle": "codex"}}])
        named = cnp.NamedPathCache().named(str(project), "sess_a")
        assert named.allows(mine) == mine
        assert named.allows(theirs) is None
        assert named.allows(loose) is None

    # A turn the worker started by itself (a background command finished) has
    # no dispatch: its transcript rows are unstamped, and its reply reaches
    # the session as this one daemon row (LifecycleObserver.on_continued).
    def _continued(self, reply, *, row=None, meta=None):
        transcript = "/w/orbital/sub_agents/claude-code/t1.jsonl"
        shown = f"[Sub-agent] claude-code continued. Summary: {reply}. Transcript: {transcript}."
        return {
            "role": "system", "source": "daemon",
            "content": shown + " This turn was started by the sub-agent itself.",
            "timestamp": "2026-12-27T12:56:31+00:00",
            "_meta": {"event": "sub_agent_terminal", "kind": "continued",
                      "handle": "claude-code", "display_content": shown,
                      "reply": reply, "cause": "success", "suppress_wake": True,
                      **(meta or {})},
            **(row or {}),
        }

    def test_a_reply_the_worker_started_itself_names(self, project, p):
        shot, folder = p("preview", "compare.png"), p("shots")
        self._session(project, [self._continued(f"Open `{shot}`, or `1.png` in `{folder}`")])
        named = cnp.NamedPathCache().named(str(project), "sess_a")
        assert named.allows(shot) == shot
        assert named.allows(folder) == folder
        # Only the reply: the daemon's wrapper around it names nothing.
        assert named.allows("/w/orbital/sub_agents/claude-code/t1.jsonl") is None

    @pytest.mark.parametrize("row, meta", [
        ({"role": "user", "source": "user"}, {}),
        ({"role": "user"}, {}),
        ({"role": "tool", "source": "management"}, {}),
        ({"source": "management"}, {}),
        ({"source": None}, {}),
        ({}, {"event": "interaction_required"}),
        ({}, {"kind": "error"}),
        ({}, {"kind": "fanout_join"}),
        ({}, {"cause": "error"}),  # the reply may be the transport's error text
    ])
    def test_a_row_that_is_not_the_workers_own_reply_does_not(self, project, p, row, meta):
        f = p("forged", "secret.txt")
        self._session(project, [self._continued(f"`{f}`", row=row, meta=meta)])
        assert cnp.NamedPathCache().named(str(project), "sess_a").allows(f) is None

    def test_a_continued_reply_names_for_its_own_session_only(self, project, p):
        f = p("w", "theirs.txt")
        self._session(project, [self._continued(f"`{f}`")], stem="sess_b")
        self._session(project, [{"role": "assistant", "content": "hi"}])
        assert cnp.NamedPathCache().named(str(project), "sess_a").allows(f) is None

    def test_growth_is_picked_up(self, project, p):
        one, two = p("g", "one.txt"), p("g", "two.txt")
        cache = cnp.NamedPathCache()
        self._session(project, [{"role": "assistant", "content": f"`{one}`"}])
        assert cache.named(str(project), "sess_a").allows(two) is None
        self._session(project, [{"role": "assistant", "content": f"`{two}`"}])
        named = cache.named(str(project), "sess_a")
        assert named.allows(two) == two and named.allows(one) == one

    def test_worker_growth_is_picked_up(self, project, p):
        late = p("w", "late.txt")
        cache = cnp.NamedPathCache()
        transcript = project / "orbital" / "sub_agents" / "codex" / "t1.jsonl"
        _write(transcript, [])
        self._session(project, [{"role": "system", "content": "m",
                                 "_meta": {"dispatch_id": "sess_a:1", "transcript_path": str(transcript)}}])
        assert cache.named(str(project), "sess_a").allows(late) is None
        _write(transcript, [{"content": f"`{late}`", "dispatch_id": "sess_a:1"}])
        assert cache.named(str(project), "sess_a").allows(late) == late

    def test_unchanged_session_reuses_the_answer(self, project, p):
        cache = cnp.NamedPathCache()
        self._session(project, [{"role": "assistant", "content": f"`{p('g', 'one.txt')}`"}])
        assert cache.named(str(project), "sess_a") is cache.named(str(project), "sess_a")

    def test_rewritten_file_is_read_again(self, project, p):
        # The rewrite is SHORTER than what was read (same file, smaller
        # size), which is what tells the reader to start over.
        old, new = p("g", "old-and-long-name.txt"), p("g", "n.txt")
        cache = cnp.NamedPathCache()
        path = project / "orbital" / "sessions" / "sess_a.jsonl"
        self._session(project, [{"role": "assistant", "content": f"`{old}`"}])
        assert cache.named(str(project), "sess_a").allows(old) == old
        path.write_text(json.dumps({"role": "assistant", "content": f"`{new}`"}) + "\n")
        named = cache.named(str(project), "sess_a")
        assert named.allows(new) == new
        assert named.allows(old) is None

    def test_unknown_or_malformed_session(self, project):
        cache = cnp.NamedPathCache()
        assert cache.named(str(project), "nope") is None
        assert cache.named(str(project), "../../etc/passwd") is None
        assert cache.named(str(project), None) is None
        assert cache.named(str(project), "") is None

    def test_another_sessions_names_do_not_count(self, project, p):
        a, b = p("x", "a.txt"), p("x", "b.txt")
        self._session(project, [{"role": "assistant", "content": f"`{a}`"}], stem="sess_a")
        self._session(project, [{"role": "assistant", "content": f"`{b}`"}], stem="sess_b")
        named = cnp.NamedPathCache().named(str(project), "sess_a")
        assert named.allows(a) == a
        assert named.allows(b) is None


# ---------------------------------------------------------------------------
# Windows, end to end through a session file (simulated on any host)
# ---------------------------------------------------------------------------

class TestSessionRowsWindowsShaped:
    """A Windows session, read through the real cache with Windows path rules
    (ntpath) on any host: JSON-escaped backslashes, forward slashes, another
    case, a folder plus an exact relative name, a worker row. The disk calls
    (``realpath``, ``isdir``) stay the host's, so only lexical hits are
    asserted positively; what a live Windows realpath does is left to CI."""

    @pytest.fixture(autouse=True)
    def _windows_rules(self, monkeypatch):
        monkeypatch.setattr(cnp, "_host_mod", lambda: ntpath)

    def _session(self, project, rows):
        _write(project / "orbital" / "sessions" / "sess_a.jsonl", rows)

    def test_backslash_forward_slash_and_case(self, project):
        self._session(project, [
            {"role": "user", "content": r"look at `C:\Users\k\out\user.txt`"},
            {"role": "assistant", "content": r"Wrote `C:\Users\k\out\log.txt` and D:/data/x.csv."},
        ])
        named = cnp.NamedPathCache().named(str(project), "sess_a")
        assert named.allows(r"C:\Users\k\out\log.txt") == r"C:\Users\k\out\log.txt"
        assert named.allows("C:/Users/k/out/log.txt") == r"C:\Users\k\out\log.txt"
        assert named.allows(r"c:\users\K\OUT\log.txt") == r"c:\users\K\OUT\log.txt"
        assert named.allows(r"D:\data\x.csv") == r"D:\data\x.csv"
        assert named.allows(r"C:\Users\k\out\user.txt") is None
        assert named.allows(r"C:\Users\k\out\log.txt.bak") is None
        assert named.allows("/Users/k/out/log.txt") is None  # drive-relative on Windows

    def test_worker_row_names_a_windows_path(self, project):
        transcript = project / "orbital" / "sub_agents" / "codex" / "t1.jsonl"
        _write(transcript, [
            {"content": r"saved C:\Users\k\run\report.html", "dispatch_id": "sess_a:1"},
            {"content": r"saved C:\Users\k\run\other.html", "dispatch_id": "sess_b:1"},
        ])
        self._session(project, [{"role": "system", "content": "m",
                                 "_meta": {"dispatch_id": "sess_a:1", "transcript_path": str(transcript)}}])
        named = cnp.NamedPathCache().named(str(project), "sess_a")
        assert named.allows("c:/users/k/run/report.html") == r"c:\users\k\run\report.html"
        assert named.allows(r"C:\Users\k\run\other.html") is None

    def test_relative_join_beside_a_windows_folder(self, project, monkeypatch):
        # Read through the cache, then asked with the Windows disk answers
        # stubbed (identity realpath, ``C:\\out`` a folder): the join rule
        # itself is under test, not a live Windows filesystem.
        self._session(project, [{"role": "assistant",
                                 "content": r"Shots are in `C:\out\`: `shots/1-row.png`."}])
        held = cnp.NamedPathCache().named(str(project), "sess_a")
        named = cnp.NamedPaths(set(held._abs.values()), set(held._rel), mod=ntpath,
                               realpath=lambda q: q)
        monkeypatch.setattr(cnp.os.path, "isdir", lambda q: ntpath.normcase(q) == r"c:\out")
        assert named.allows(r"C:\out\shots\1-row.png") == r"C:\out\shots\1-row.png"
        assert named.allows(r"C:\OUT\Shots\1-Row.png") == r"C:\OUT\Shots\1-Row.png"
        assert named.allows(r"C:\out\secret.txt") is None
        assert named.allows(r"C:\out\shots\..\secret.txt") is None


# ---------------------------------------------------------------------------
# The host's path rules come from os.path, not sys.platform
# ---------------------------------------------------------------------------

class TestHostRules:
    """Route tests patch ``sys.platform`` globally (``files_v2.sys.platform =
    "darwin"`` for the reveal route). On the Windows CI runner that flipped
    this module to POSIX rules while every real path was ``C:\\…``, so nothing
    a chat named matched. The rules follow ``os.path``, like the disk calls."""

    def test_a_patched_sys_platform_does_not_change_the_rules(self, tmp_path, monkeypatch):
        f = str(tmp_path / "out" / "x.txt")
        other = "darwin" if os.name == "nt" else "win32"
        monkeypatch.setattr("sys.platform", other)
        assert cnp._host_mod() is os.path
        assert cnp.expand(f) == f
        assert cnp.NamedPaths({f}, set()).allows(f) == f
