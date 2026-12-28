"""The development script that turns one-file topics into folders
(scripts/dev/convert_topic_pages.py)."""
import importlib.util
import os

import pytest

from agent_os.agent import topic_move, topics

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "dev", "convert_topic_pages.py")
_spec = importlib.util.spec_from_file_location("convert_topic_pages", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

CI = ("---\nformat: 1\ntitle: CI\nwhen: Before changing CI\ngroup: Building\n---\n\nWords of my own.\n\n"
      "- Always ask first\n  <!--mem id:ask created:2026-01-01 kind:rule odd:x-->\n\n## Old heading\n"
      "- Runner is macos-14\n  <!--mem id:run created:2026-01-02 also:releasing-->\n  - with  detail\n- No id yet\n\n"
      "<!--links:start (built by Orbital)-->\nSee also:\n* Tag last → `releasing.md` in this folder\n"
      "* Replaced notes of this topic → `history/ci.md` in this folder\n<!--links:end-->\n")
RELEASING = "---\nformat: 1\ntitle: Releasing\nwhen: Before a release\n---\n\n- Tag last\n  <!--mem id:tag also:ci-->\n"


@pytest.fixture
def ws(tmp_path):
    files = {"topics/ci.md": CI, "topics/releasing.md": RELEASING, "topics/_group-building.md": "# Building\n",
             "topics/_tray.md": "- Loose\n  <!--mem id:loose-->\n", "topics/history/ci.md": "- Gone\n  <!--mem id:gone-->\n",
             "INDEX.md": "# INDEX\n\n- `web/` — the pages\n", "LESSONS.md": f"# LESSONS\n\n{script._OLD_MOVED_LINE}\n"}
    for rel, text in files.items():
        p = tmp_path / "orbital" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    topics.update_state(str(tmp_path), format=1, adopted="2026-12-26")
    return str(tmp_path)


def files(ws):
    """Every file by its path from the project, with "/" on every system."""
    return {os.path.relpath(os.path.join(b, n), ws).replace(os.sep, "/"): open(os.path.join(b, n), "rb").read()
            for b, _d, names in os.walk(ws) for n in names}


def test_every_note_of_a_page_is_in_a_folder_of_its_name(ws, capsys):
    was = files(ws)
    assert script.main(["x", ws]) == 0
    assert "4 notes of 2 topics" in capsys.readouterr().out
    folder = os.path.join(ws, "orbital", "topics")
    assert sorted(os.listdir(folder)) == ["_tray.md", "ci", "history", "releasing"]
    ci = topics.read_page(ws, "ci")
    assert (ci.title, ci.when, ci.fields["format"], "group" in ci.fields) == ("CI", "Before changing CI", "2", False)
    assert ci.body.strip() == "Words of my own."
    assert [b.id for b in ci.notes][0] == "ask" and {b.id for b in ci.notes} == {"ask", "run", "no-id-yet"}
    assert "odd:x" in ci.notes[0].raw and "  - with  detail" in next(b for b in ci.notes if b.id == "run").lines
    now = files(ws)
    assert b"Tag last" in now["orbital/topics/ci/_list.md"] and b"history/ci.md" in now["orbital/topics/ci/_list.md"]
    assert b"orbital/topics/ci/_list.md" in now["orbital/INDEX.md"] and b"`web/`" in now["orbital/INDEX.md"]
    backup, = os.listdir(os.path.join(ws, "orbital", "backups"))
    for rel in was:
        if "topics/" in rel or rel.endswith(("INDEX.md", "LESSONS.md")):
            assert now[rel.replace("orbital", f"orbital/backups/{backup}", 1)] == was[rel]
    topic_move.settle(ws)                                   # the app opens it: nothing is left to do
    assert files(ws) == now
    assert script.main(["x", ws]) == 1 and files(ws) == now


def test_it_stops_without_a_trace_when_something_is_in_the_way(ws, monkeypatch):
    was = files(ws)
    with monkeypatch.context() as m:
        m.setattr(script.topics, "add_notes", lambda *a, **k: [])
        with pytest.raises(script.Stop):
            script.convert(ws)
    assert {k: v for k, v in files(ws).items() if "backups" not in k} == was
    with open(os.path.join(ws, "orbital", "topics", "odd.md"), "w") as f:
        f.write("---\nformat: 3\n---\n- x\n")
    was = files(ws)
    assert script.main(["x", ws]) == 1 and files(ws) == was


def notes_of(ws):
    return {n: {b.id for b in topics.read_page(ws, n).notes} for n in topics.topic_names(ws)}


@pytest.mark.parametrize("at", ["releasing.md", "_group-building.md", "LESSONS.md"])
def test_a_run_that_failed_while_removing_old_files_is_finished_by_the_next(ws, monkeypatch, at):
    def failing(real):
        def call(path, *a, **k):
            if os.path.basename(path) == at:
                raise OSError("busy")
            return real(path, *a, **k)
        return call
    with monkeypatch.context() as m:
        m.setattr(topics, "_remove", failing(topics._remove))
        m.setattr(os, "remove", failing(os.remove))
        m.setattr(topics, "_replace_bytes", failing(topics._replace_bytes))
        with pytest.raises(OSError):
            script.convert(ws)
    script.convert(ws)
    folder = os.path.join(ws, "orbital", "topics")
    assert sorted(os.listdir(folder)) == ["_tray.md", "ci", "history", "releasing"]
    assert notes_of(ws) == {"ci": {"ask", "run", "no-id-yet"}, "releasing": {"tag"}}
    assert topics.read_page(ws, "ci").body.strip() == "Words of my own."
    assert topic_move.MOVED_LINE.encode() in files(ws)["orbital/LESSONS.md"]


def test_a_failure_takes_away_only_what_this_run_wrote(ws, monkeypatch):
    mine = os.path.join(ws, "orbital", "topics", "ci", "sketch.txt")
    os.makedirs(os.path.dirname(mine))
    with open(mine, "w") as f:
        f.write("mine")
    was = files(ws)
    real = topics.add_notes

    def add(w, name, *a, **k):
        if name == "releasing":
            raise OSError("disk full")
        return real(w, name, *a, **k)
    monkeypatch.setattr(topics, "add_notes", add)
    with pytest.raises(OSError):
        script.convert(ws)
    assert {k: v for k, v in files(ws).items() if "backups" not in k} == was


def test_a_folder_with_other_notes_is_in_the_way(ws):
    folder = os.path.join(ws, "orbital", "topics", "ci")
    os.makedirs(folder)
    with open(os.path.join(folder, "other.md"), "w") as f:
        f.write("- Something else\n")
    was = files(ws)
    assert script.main(["x", ws]) == 1 and files(ws) == was
