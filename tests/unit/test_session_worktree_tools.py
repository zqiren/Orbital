"""Session worktree: the manager's file tools and shell work in the worktree,
while every orbital/ path goes to the project folder."""
import json
import os
import sys

import pytest

from agent_os.agent.tools._path_utils import remap_orbital
from agent_os.agent.tools.edit import EditTool
from agent_os.agent.tools.read import ReadTool
from agent_os.agent.tools.shell import ShellTool
from agent_os.agent.tools.write import WriteTool


def _dirs(tmp_path):
    proj = tmp_path / "proj"
    wt = tmp_path / "wt"
    (proj / "orbital").mkdir(parents=True)
    wt.mkdir()
    return str(proj), str(wt)


def test_remap_is_identity_without_a_worktree(tmp_path):
    proj, _wt = _dirs(tmp_path)
    for p in ("orbital/PROJECT_STATE.md", "src/a.py", "/abs/x"):
        assert remap_orbital(proj, None, p) == p
        assert remap_orbital(proj, proj, p) == p


def test_remap_sends_orbital_paths_home(tmp_path):
    proj, wt = _dirs(tmp_path)
    assert remap_orbital(wt, proj, "orbital/PROJECT_STATE.md") == os.path.join(proj, "orbital", "PROJECT_STATE.md")
    assert remap_orbital(wt, proj, "./orbital") == os.path.join(proj, "orbital")
    assert remap_orbital(wt, proj, os.path.join(wt, "orbital", "LESSONS.md")) == os.path.join(proj, "orbital", "LESSONS.md")
    assert remap_orbital(wt, proj, "src/orbital/x.py") == "src/orbital/x.py"
    assert remap_orbital(wt, proj, "orbitals.md") == "orbitals.md"


def test_write_goes_to_worktree_and_memory_to_project(tmp_path):
    proj, wt = _dirs(tmp_path)
    tool = WriteTool(workspace=wt, memory_home=proj, session_id="s")
    out = tool.execute(path="src/new.py", content="print(1)\n")
    assert json.loads(out.content)["status"] == "success"
    assert os.path.isfile(os.path.join(wt, "src", "new.py"))
    assert not os.path.exists(os.path.join(proj, "src"))
    out = tool.execute(path="orbital/LESSONS.md", content="# Lessons\n")
    assert not out.content.startswith("Error"), out.content
    assert os.path.isfile(os.path.join(proj, "orbital", "LESSONS.md"))
    assert not os.path.exists(os.path.join(wt, "orbital"))
    # The project's other files are still out of bounds for writes.
    assert tool.execute(path=os.path.join(proj, "README.md"), content="x").content.startswith("Error")


def test_edit_memory_file_in_project(tmp_path):
    proj, wt = _dirs(tmp_path)
    with open(os.path.join(proj, "orbital", "DECISIONS.md"), "w") as f:
        f.write("# Decisions\nold line\n")
    tool = EditTool(workspace=wt, memory_home=proj, session_id="s")
    out = tool.execute(path="orbital/DECISIONS.md", old_text="old line", new_text="new line")
    assert not out.content.startswith("Error"), out.content
    assert "new line" in open(os.path.join(proj, "orbital", "DECISIONS.md")).read()


def test_read_orbital_path_reads_the_project_copy(tmp_path):
    proj, wt = _dirs(tmp_path)
    with open(os.path.join(proj, "orbital", "INDEX.md"), "w") as f:
        f.write("project index")
    os.makedirs(os.path.join(wt, "orbital"))
    with open(os.path.join(wt, "orbital", "INDEX.md"), "w") as f:
        f.write("stale worktree copy")
    with open(os.path.join(wt, "code.py"), "w") as f:
        f.write("worktree code")
    roots = [wt, os.path.join(proj, "orbital"), proj]
    tool = ReadTool(workspace=wt, read_roots=lambda: roots, memory_home=proj)
    assert "project index" in tool.execute(path="orbital/INDEX.md").content
    assert "worktree code" in tool.execute(path="code.py").content


@pytest.mark.skipif(sys.platform == "win32",
                    reason="runs the POSIX shell path (os_type='macos' + pwd)")
def test_shell_runs_in_the_working_folder(tmp_path):
    proj, wt = _dirs(tmp_path)
    tool = ShellTool(workspace=proj, os_type="macos", cwd=wt)
    out = tool.execute(command="pwd")
    assert os.path.realpath(wt) in out.content
    plain = ShellTool(workspace=proj, os_type="macos")
    assert os.path.realpath(proj) in plain.execute(command="pwd").content
