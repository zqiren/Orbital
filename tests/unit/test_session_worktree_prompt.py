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
    wt = PromptBuilder().build(_ctx(working_dir="/data/worktrees/p/fix", working_branch="orbital/fix"))
    assert wt[0] == plain[0]  # cached prefix
    assert wt[1] == plain[1]  # semi-stable
    assert wt[2] != plain[2]
    assert "/data/worktrees/p/fix" in wt[2]
    assert "orbital/fix" in wt[2]
    assert "/p/proj/orbital/" in wt[2]  # memory stays in the project folder


def test_same_folder_is_not_a_worktree():
    plain = PromptBuilder().build(_ctx())
    same = PromptBuilder().build(_ctx(working_dir="/p/proj"))
    assert same == plain
