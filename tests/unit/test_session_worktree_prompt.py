"""Session worktree: where the working-folder text lands in the prompt.

The cached prefix and the semi-stable block are shared by every session of
a project, so a worktree session must leave both byte-identical; the
working folder rides the per-call tail only.
"""
from agent_os.agent.prompt_builder import PromptBuilder, PromptContext
from agent_os.daemon_v2.models import Autonomy


def _ctx(**kw):
    base = dict(workspace="/p/proj", model="m", autonomy=Autonomy.HANDS_OFF,
                enabled_agents=[], tool_names=["read", "write", "shell"],
                os_type="macos", datetime_now="2026-12-03T10:00:00",
                project_name="proj")
    base.update(kw)
    return PromptContext(**base)


def test_project_folder_session_has_no_working_folder_line():
    cached, semi, tail = PromptBuilder().build(_ctx())
    assert "Working folder" not in cached + semi + tail


def test_worktree_session_keeps_prefix_and_semi_stable_identical():
    plain = PromptBuilder().build(_ctx())
    wt = PromptBuilder().build(_ctx(working_dir="/data/worktrees/p/fix",
                                    working_base_branch="main"))
    assert wt[0] == plain[0]  # cached prefix
    assert wt[1] == plain[1]  # semi-stable
    assert wt[2] != plain[2]
    assert "/data/worktrees/p/fix" in wt[2]
    assert "/p/proj/orbital/" in wt[2]  # memory stays in the project folder


def test_worktree_line_names_the_starting_branch_not_a_saved_one():
    """The agent may rename or switch the branch in its shell: the line says
    where the worktree started and leaves the current branch to git."""
    tail = PromptBuilder().build(_ctx(working_dir="/data/worktrees/p/fix",
                                      working_base_branch="main"))[2]
    line = next(l for l in tail.splitlines() if l.startswith("Working folder:"))
    assert line == (
        "Working folder: /data/worktrees/p/fix (a git worktree of this project, "
        "started from `main`). This session's file tools, relative paths and shell "
        "work there, not in /p/proj. Project memory stays in /p/proj/orbital/.")
    assert "on branch" not in tail


def test_no_starting_branch_omits_the_clause():
    """A checkout the user made, or a worktree started from a detached HEAD."""
    tail = PromptBuilder().build(_ctx(working_dir="/data/worktrees/p/fix"))[2]
    line = next(l for l in tail.splitlines() if l.startswith("Working folder:"))
    assert line == (
        "Working folder: /data/worktrees/p/fix (a git worktree of this project). "
        "This session's file tools, relative paths and shell work there, not in "
        "/p/proj. Project memory stays in /p/proj/orbital/.")
    assert "started from" not in tail and "branch" not in line


def test_worker_brief_names_the_starting_branch_only(tmp_path, monkeypatch):
    from agent_os.agent import sub_agent_prompt
    from agent_os.agent.sub_agent_prompt import render_sub_agent_prompt
    # Windows folds the brief onto one line; the sentence is read line by line here.
    monkeypatch.setattr(sub_agent_prompt, "_single_line_prompt", lambda *a, **k: False)
    ws = str(tmp_path / "proj")
    kw = dict(workspace=ws, namespace=None, agent_slug="codex", enabled_sub_agents=["codex"])
    started = render_sub_agent_prompt(**kw, working_dir="/wt/fix", base_branch="main")
    line = next(l for l in started.splitlines() if "git worktree" in l)
    assert line == ("This session works in a git worktree of it, started from `main`: "
                    "/wt/fix (your current folder). Make code changes there; the project "
                    "files below stay at the paths given.")
    user_made = render_sub_agent_prompt(**kw, working_dir="/wt/fix")
    line = next(l for l in user_made.splitlines() if "git worktree" in l)
    assert line == ("This session works in a git worktree of it: /wt/fix (your current "
                    "folder). Make code changes there; the project files below stay at "
                    "the paths given.")
    plain = render_sub_agent_prompt(**kw)
    assert "git worktree" not in plain


def test_same_folder_is_not_a_worktree():
    plain = PromptBuilder().build(_ctx())
    same = PromptBuilder().build(_ctx(working_dir="/p/proj"))
    assert same == plain
