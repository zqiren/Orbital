# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 229 step 2: one skills list for the own agent and for workers.

Skills are grouped by the folder that holds them, the folder's path is said
once, every skill is listed by its directory name, and one description cap
for all of them keeps the list within a fixed number of tokens.
"""

from __future__ import annotations

import os

import pytest

from agent_os.agent import skills as skills_mod
from agent_os.agent.memory_entries import est_tokens
from agent_os.agent.prompt_builder import Autonomy, PromptBuilder, PromptContext
from agent_os.agent.skills import (
    SKILLS_LIST_BUDGET_TOKENS, WORKER_SKILL_DESCRIPTION_MAX, cap_skill_description,
    render_skill_list, worker_skills, worker_skills_note)

EN = "Collect the week's merged changes, group them by area and write a short report. " * 6
ZH = "整理本周合并的改动，按模块分组，写一份给团队看的简短报告，并附上链接。" * 10


def _rows(n, folder="/u/.agents/skills"):
    return [{"path": f"{folder}/skill-{i:03d}/SKILL.md", "description": (EN, ZH)[i % 2]}
            for i in range(n)]


def _entries(text):
    """``[(SKILL.md path, description)]``: each heading with the handle put in."""
    out, pattern = [], None
    for line in text.split("\n"):
        if line.startswith("Skills in "):
            pattern = line[len("Skills in "):-1]
        else:
            handle, _, desc = line[len("- "):].partition(": ")
            out.append((pattern.replace("<name>", handle), desc))
    return out


def _render_at(rows, cap):
    """The one-folder list at a given cap, written out independently."""
    lines = ["Skills in /u/.agents/skills/<name>/SKILL.md:"]
    for r in rows:
        desc = cap_skill_description(r["description"], cap)
        handle = r["path"].split("/")[-2]
        lines.append(f"- {handle}: {desc}" if desc else f"- {handle}")
    return "\n".join(lines)


def test_each_folder_is_stated_once_in_order_of_first_appearance():
    assert render_skill_list([
        {"path": "orbital/skills/deploy/SKILL.md", "description": "Deploy the site."},
        {"path": "/u/.claude/skills/alpha/SKILL.md", "description": "A."},
        {"path": "/u/.agents/skills/mid/SKILL.md", "description": ""},
        {"path": "/u/.claude/skills/zeta/SKILL.md", "description": "Z."},
    ]) == (
        "Skills in orbital/skills/<name>/SKILL.md:\n"
        "- deploy: Deploy the site.\n"
        "Skills in /u/.claude/skills/<name>/SKILL.md:\n"
        "- alpha: A.\n"
        "- zeta: Z.\n"
        "Skills in /u/.agents/skills/<name>/SKILL.md:\n"
        "- mid")


def test_equal_input_gives_equal_bytes():
    assert render_skill_list(_rows(58)).encode() == render_skill_list(_rows(58)).encode()


def test_five_skills_keep_the_longest_descriptions():
    rows = _rows(5)
    text = render_skill_list(rows)
    assert est_tokens(text) <= SKILLS_LIST_BUDGET_TOKENS == 2000
    assert text == _render_at(rows, WORKER_SKILL_DESCRIPTION_MAX)


def test_58_skills_fit_with_the_largest_cap_that_does():
    rows = _rows(58)
    text = render_skill_list(rows)
    assert est_tokens(text) <= SKILLS_LIST_BUDGET_TOKENS
    assert [p for p, _ in _entries(text)] == [r["path"] for r in rows]
    cap = max(c for c in range(WORKER_SKILL_DESCRIPTION_MAX + 1)
              if est_tokens(_render_at(rows, c)) <= SKILLS_LIST_BUDGET_TOKENS)
    assert 0 < cap < WORKER_SKILL_DESCRIPTION_MAX
    assert text == _render_at(rows, cap)
    assert all(desc.endswith("…") for _, desc in _entries(text))


def test_300_skills_print_every_name_and_no_description():
    rows = [{**r, "path": r["path"].replace("skill-", "a-fairly-long-skill-name-")}
            for r in _rows(300)]
    text = render_skill_list(rows)
    assert est_tokens(text) > SKILLS_LIST_BUDGET_TOKENS
    assert _entries(text) == [(r["path"], "") for r in rows]


@pytest.mark.parametrize("cap", [0, 1])
def test_a_cap_with_room_for_no_text_gives_no_description(cap):
    assert cap_skill_description("Deploy the site.", cap) == ""


# ---- both callers --------------------------------------------------------------


def _skill(root, dir_name, name, desc):
    d = os.path.join(str(root), dir_name)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "SKILL.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"---\nname: {name}\ndescription: {desc}\n---\n\nBody.\n")
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    ws, home, gdir = tmp_path / "ws", tmp_path / "home", tmp_path / "data" / "skills"
    ws.mkdir()
    home.mkdir()
    monkeypatch.setattr(skills_mod, "_global_skills_dir", str(gdir))
    monkeypatch.setenv("ORBITAL_SKILLS_HOME", str(home))
    return ws, home, gdir


def _own(ws):
    text = PromptBuilder(workspace=str(ws))._skills(PromptContext(
        workspace=str(ws), model="m", autonomy=Autonomy.HANDS_OFF,
        enabled_agents=[], tool_names=["read"], os_type="macos",
        datetime_now="2026-12-28T10:00:00"))
    return text.split("Skills available:\n", 1)[1]


def _worker(ws):
    return worker_skills_note(worker_skills(str(ws), "aider")).split("\n", 1)[1]


def test_both_callers_give_the_same_text_for_the_same_skills(env):
    ws, home, gdir = env
    _skill(gdir, "pdf-tidy", "PDF Tidy", ZH)
    for i in range(40):
        _skill(home / (".agents", ".claude")[i % 2] / "skills", f"s{i:02d}", f"s{i:02d}", (EN, ZH)[i % 2])
    assert _own(ws) == _worker(ws)
    assert _own(ws) == _own(ws)


def test_a_skill_is_listed_by_directory_name_and_its_path_can_be_rebuilt(env):
    ws, home, _gdir = env
    _skill(ws / "orbital" / "skills", "weekly", "Weekly Report", "Report.")
    path = _skill(home / ".agents" / "skills", "pdf_tools", "PDF Tidy", "Tidy PDFs.")
    own, worker = _own(ws), _worker(ws)
    assert _entries(own) == [("orbital/skills/weekly/SKILL.md", "Report."), (path, "Tidy PDFs.")]
    assert _entries(worker) == [
        (os.path.join(str(ws), "orbital", "skills", "weekly", "SKILL.md"), "Report."),
        (path, "Tidy PDFs.")]
    for text in (own, worker):
        assert "Weekly Report" not in text and "PDF Tidy" not in text
