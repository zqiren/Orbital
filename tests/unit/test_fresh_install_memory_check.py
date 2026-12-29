# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The upgrade job's memory check (tests/fresh_install/memory-check.mjs).

CI's upgrade job plants the made-up memory of ``memory_seed/`` in a project of
the previous release and checks it after the new build's first use. Here the
same seed and the same check run on this tree's code, and on projects with
something broken: a check that passes those is no check.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from agent_os.agent import asks, state_blocks, topic_move, topics
from agent_os.daemon_v2.agent_manager import AgentManager
from agent_os.daemon_v2.models import AgentConfig
from agent_os.daemon_v2.provider_errors import ProviderConfigError

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "tests" / "fresh_install" / "memory-check.mjs"
SEED = REPO / "tests" / "fresh_install" / "memory_seed"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def run(what, ws):
    return subprocess.run(["node", str(SCRIPT), what, str(ws)], capture_output=True,
                          text=True, encoding="utf-8", timeout=60)


@pytest.fixture
def planted(tmp_path):
    result = run("plant", tmp_path)
    assert result.returncode == 0, result.stderr
    return tmp_path


@pytest.fixture
def upgraded(planted):
    asks.migrate_project(str(planted))                         # what the app's start does to every project
    topic_move._used.clear()
    topic_move.first_use(str(planted))
    return planted


def edit(path, old, new):
    raw = path.read_bytes()
    assert raw.count(old) == 1
    path.write_bytes(raw.replace(old, new))


def backup_of(ws):
    return next((ws / "orbital" / "backups").glob("before-topics-*"))


def failed_with(ws, *said):
    result = run("check", ws)
    assert result.returncode == 1, result.stdout
    lines = result.stderr.strip().splitlines()
    assert len(lines) == len(said), lines
    for line, start in zip(lines, said):
        assert line.startswith(start), lines


def test_the_seed_still_has_the_bytes_that_matter():
    raw = (SEED / "LESSONS.md").read_bytes()
    assert raw.count(b"\n") == raw.count(b"\r\n") > 10          # git converted nothing
    assert b"\r" not in (SEED / "DECISIONS.md").read_bytes()


def test_the_seed_survives_the_first_use_and_a_restart(upgraded):
    first = run("check", upgraded)
    assert first.returncode == 0, first.stderr
    topic_move._used.clear()                                   # Orbital was started again
    topic_move.first_use(str(upgraded))
    again = run("check", upgraded)
    assert again.returncode == 0, again.stderr
    assert again.stdout == first.stdout


def test_an_agent_start_without_a_key_changes_the_memory_first(planted):
    """How the CI job brings about the first use without a model."""
    manager = AgentManager(project_store=MagicMock(), ws_manager=MagicMock(), sub_agent_manager=MagicMock(),
                           activity_translator=MagicMock(), process_manager=MagicMock())
    manager._platform_provider = None
    config = AgentConfig(workspace=str(planted), model="", api_key="", provider="custom", sdk="openai")

    async def start():
        with pytest.raises(ProviderConfigError) as refused:
            await manager.start_agent("p", config, session_id="p_1")
        assert refused.value.code == "missing_api_key"

    asyncio.run(start())
    result = run("check", planted)
    assert result.returncode == 0, result.stderr


def test_a_project_that_was_not_changed_does_not_pass(planted):
    result = run("check", planted)
    assert result.returncode == 1
    assert "backup: want one finished" in result.stderr and "not queued for sorting" in result.stderr


def test_a_dropped_note_is_caught(upgraded):
    note = topic_move.old_notes(str(upgraded), "LESSONS.md")[2]
    topic_move.remove_old(str(upgraded), "LESSONS.md", [note])
    failed_with(upgraded, 'LOST: "Clear the page cache after a price change')


@pytest.mark.parametrize("rel", ["instructions/user_directives.md", "sub_agents/codex/MEMORY.md", "PROJECT_STATE.md"])
def test_a_note_dropped_from_any_other_file_is_caught(upgraded, rel):
    path = upgraded / "orbital" / rel
    text = path.read_bytes().decode("utf-8")
    note = state_blocks.parse(text)[1][0]
    edit(path, note.raw.encode("utf-8"), b"")
    failed_with(upgraded, "LOST: ")


def test_a_note_is_fine_in_a_topic_or_the_tray_but_only_there(upgraded):
    ws = str(upgraded)
    one, two = topic_move.old_notes(ws, "DECISIONS.md")[:2]
    topics.add_notes(ws, "ordering", [one.lines], title="Ordering", when="Changing how people order")
    topics.add_notes(ws, topics.TRAY, [two.lines])
    failed_with(upgraded, 'DOUBLED: "Orders close at 18:00', 'DOUBLED: "User rule: never charge')
    topic_move.remove_old(ws, "DECISIONS.md", [one, two])
    result = run("check", upgraded)
    assert result.returncode == 0, result.stderr
    assert "1 in a topic, 1 in the tray" in result.stdout


def test_a_note_twice_in_one_file_is_caught(upgraded):
    path = upgraded / "orbital" / "DECISIONS_ARCHIVE.md"
    path.write_bytes(path.read_bytes() + "\n- 夏季周日不营业。\n".encode())
    failed_with(upgraded, "DOUBLED: ")


def test_one_changed_byte_in_the_backup_is_caught(upgraded):
    edit(backup_of(upgraded) / "LESSONS.md", b"phone numbers for a day", b"phone numbers for a dax")
    failed_with(upgraded, "backup: LESSONS.md is not byte-identical")


def test_a_missing_backup_file_and_changed_line_endings_are_caught(upgraded):
    (backup_of(upgraded) / "sub_agents" / "codex" / "MEMORY.md").unlink()
    lessons = upgraded / "orbital" / "LESSONS.md"
    lessons.write_bytes(lessons.read_bytes().replace(b"\r\n", b"\n"))
    failed_with(upgraded, "backup: sub_agents/codex/MEMORY.md is missing", "line endings: LESSONS.md")


def test_both_upgrade_jobs_run_the_check():
    jobs = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    for name in ("fresh-install-macos", "fresh-install-windows"):
        steps = [s["run"] for s in jobs[name]["steps"] if "scenario.mjs" in s.get("run", "")]
        assert len(steps) == 1 and "--memory-check" in steps[0]
