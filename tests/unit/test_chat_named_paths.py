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


class TestSessionRows:
    def _session(self, project, rows, stem="sess_a"):
        _write(project / "orbital" / "sessions" / f"{stem}.jsonl", rows)

    def test_agent_rows_name_user_and_tool_rows_do_not(self, project):
        self._session(project, [
            {"role": "user", "content": "read `/tmp/u/user.txt`"},
            {"role": "tool", "content": '{"path": "/tmp/t/tool.txt"}'},
            {"role": "system", "content": "/tmp/s/system.txt"},
            {"role": "assistant", "content": "Done: `/tmp/a/agent.txt`"},
        ])
        named = cnp.NamedPathCache().named(str(project), "sess_a")
        assert named.allows("/tmp/a/agent.txt") == "/tmp/a/agent.txt"
        for p in ("/tmp/u/user.txt", "/tmp/t/tool.txt", "/tmp/s/system.txt"):
            assert named.allows(p) is None, p

    def test_agent_tool_call_arguments_name(self, project):
        self._session(project, [{"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "ask", "arguments": json.dumps({"detail": "See `/tmp/ask/a.md`"})}}]}])
        assert cnp.NamedPathCache().named(str(project), "sess_a").allows("/tmp/ask/a.md")

    def test_worker_rows_of_this_session_only(self, project):
        transcript = project / "orbital" / "sub_agents" / "codex" / "t1.jsonl"
        _write(transcript, [
            {"content": "wrote /tmp/w/mine.txt", "dispatch_id": "sess_a:1111", "chunk_type": "response"},
            {"content": "wrote /tmp/w/theirs.txt", "dispatch_id": "sess_b:2222", "chunk_type": "response"},
            {"content": "wrote /tmp/w/loose.txt", "chunk_type": "response"},
        ])
        self._session(project, [{"role": "system", "content": "[Sub-agent] Message sent to codex",
                                 "_meta": {"dispatch_id": "sess_a:1111", "transcript_path": str(transcript),
                                           "handle": "codex"}}])
        named = cnp.NamedPathCache().named(str(project), "sess_a")
        assert named.allows("/tmp/w/mine.txt")
        assert named.allows("/tmp/w/theirs.txt") is None
        assert named.allows("/tmp/w/loose.txt") is None

    def test_growth_is_picked_up(self, project):
        cache = cnp.NamedPathCache()
        self._session(project, [{"role": "assistant", "content": "`/tmp/g/one.txt`"}])
        assert cache.named(str(project), "sess_a").allows("/tmp/g/two.txt") is None
        self._session(project, [{"role": "assistant", "content": "`/tmp/g/two.txt`"}])
        named = cache.named(str(project), "sess_a")
        assert named.allows("/tmp/g/two.txt") and named.allows("/tmp/g/one.txt")

    def test_worker_growth_is_picked_up(self, project):
        cache = cnp.NamedPathCache()
        transcript = project / "orbital" / "sub_agents" / "codex" / "t1.jsonl"
        _write(transcript, [])
        self._session(project, [{"role": "system", "content": "m",
                                 "_meta": {"dispatch_id": "sess_a:1", "transcript_path": str(transcript)}}])
        assert cache.named(str(project), "sess_a").allows("/tmp/w/late.txt") is None
        _write(transcript, [{"content": "`/tmp/w/late.txt`", "dispatch_id": "sess_a:1"}])
        assert cache.named(str(project), "sess_a").allows("/tmp/w/late.txt")

    def test_unchanged_session_reuses_the_answer(self, project):
        cache = cnp.NamedPathCache()
        self._session(project, [{"role": "assistant", "content": "`/tmp/g/one.txt`"}])
        assert cache.named(str(project), "sess_a") is cache.named(str(project), "sess_a")

    def test_rewritten_file_is_read_again(self, project):
        cache = cnp.NamedPathCache()
        path = project / "orbital" / "sessions" / "sess_a.jsonl"
        self._session(project, [{"role": "assistant", "content": "`/tmp/g/old-and-long-name.txt`"}])
        assert cache.named(str(project), "sess_a").allows("/tmp/g/old-and-long-name.txt")
        path.write_text(json.dumps({"role": "assistant", "content": "`/tmp/g/n.txt`"}) + "\n")
        named = cache.named(str(project), "sess_a")
        assert named.allows("/tmp/g/n.txt")
        assert named.allows("/tmp/g/old-and-long-name.txt") is None

    def test_unknown_or_malformed_session(self, project):
        cache = cnp.NamedPathCache()
        assert cache.named(str(project), "nope") is None
        assert cache.named(str(project), "../../etc/passwd") is None
        assert cache.named(str(project), None) is None
        assert cache.named(str(project), "") is None

    def test_another_sessions_names_do_not_count(self, project):
        self._session(project, [{"role": "assistant", "content": "`/tmp/x/a.txt`"}], stem="sess_a")
        self._session(project, [{"role": "assistant", "content": "`/tmp/x/b.txt`"}], stem="sess_b")
        named = cnp.NamedPathCache().named(str(project), "sess_a")
        assert named.allows("/tmp/x/b.txt") is None
