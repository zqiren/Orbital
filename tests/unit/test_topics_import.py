"""Merging the notes other agents keep into the topic pages
(agent_os/agent/topic_import.py). The model is a stand-in."""
import asyncio
import contextlib
import json
import os
import sys

import pytest

from agent_os.agent import state_blocks, topic_import, topic_tidy, topic_views, topics
from tests.unit.test_topics_tidy import answer, drain, started
from tests.unit.topic_standin import StandIn


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr(topics, "ENABLED", True)
    home = tmp_path / "home"
    folder = tmp_path / "project"
    folder.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))         # what Windows reads instead
    claude = home / ".claude" / "projects" / "x" / "memory"
    claude.mkdir(parents=True)
    from agent_os.onboarding import workspace_pointers
    monkeypatch.setattr(workspace_pointers, "claude_memory_dirs",
                        lambda w: [str(claude)] if any(claude.iterdir()) else [])
    return started(str(folder))


def claude(ws):
    return os.path.join(os.path.dirname(ws), "home", ".claude", "projects", "x", "memory")


def write(folder, name, text):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
        f.write(text)


NOTE = "---\nname: n{i}\ndescription: Fact number {i} in one line\ntype: project\n---\n\nThe body of {i}.\n\n- a point\n  - kind: deeper\n"


def some_notes(ws, n=30):
    for i in range(n):
        write(claude(ws), f"note_{i}.md", NOTE.format(i=i))
    write(claude(ws), "MEMORY.md", "# Memory\n- [N0](note_0.md) — zero\n")
    write(os.path.join(ws, ".workbuddy", "memory"), "2026-03-01.md",
          "# 2026-03-01\n" + "".join(f"- Did thing {i} because of reason {i}\n" for i in range(9)))


def every(ws):
    return {topics.words(b): (n, b) for n in (*topics.topic_names(ws), topics.TRAY)
            for b in topics.read_page(ws, n).notes}


def test_finding_the_notes_writes_nothing_and_starts_nothing(ws):
    some_notes(ws)
    found = {f["agent"]: f for f in topic_import.folders(ws)}
    assert found["Claude Code"]["count"] == 30 and found["Claude Code"]["state"] == "found"
    assert found["WorkBuddy"]["count"] == 1
    assert topic_tidy.next_job(ws) is None
    assert "merged" not in topics.read_state(ws)
    assert any("Claude Code's own notes" in ln for ln in topic_views.index_lines(ws))


@pytest.mark.parametrize("seed", range(3))
def test_after_the_click_every_note_is_in_a_topic_word_for_word(ws, seed):
    some_notes(ws, 45)
    before = {n: open(os.path.join(claude(ws), n), "rb").read() for n in os.listdir(claude(ws))}
    assert topic_import.start(ws) and not topic_import.start(ws)
    drain(ws, StandIn(seed, bad_every=6))
    assert {f["state"] for f in topic_import.folders(ws)} == {"merged"}
    here = {}
    for n in (*topics.topic_names(ws), topics.TRAY):
        for b in (*topics.read_page(ws, n).notes, *topics.read_history(ws, n).notes):
            here[topics.words(b)] = b
    for i in range(45):
        b = here[f"Fact number {i} in one line The body of {i}. - a point - kind: deeper"]
        assert b.fields["by"] == "claude" and b.fields["source"] == f"~/.claude/projects/x/memory/note_{i}.md"
        assert b.created
    assert any(w.startswith("Fact: Did thing") for w in here)
    assert not any("own notes" in ln for ln in topic_views.index_lines(ws))
    assert {n: open(os.path.join(claude(ws), n), "rb").read() for n in os.listdir(claude(ws))} == before


def test_later_changes_go_to_the_tray_and_a_changed_note_replaces_its_copy(ws):
    some_notes(ws, 4)
    topic_import.start(ws)
    drain(ws, StandIn(1))
    old = next(b for w, (_n, b) in every(ws).items() if w.startswith("Fact number 2 "))
    write(claude(ws), "note_2.md", NOTE.format(i=2).replace("a point", "a changed point"))
    write(claude(ws), "note_9.md", NOTE.format(i=9))
    write(os.path.join(ws, ".workbuddy", "memory"), "2026-03-01.md",
          "# 2026-03-01\n- Did thing 1 because of reason 1\n- A new line in the diary today\n")
    model = StandIn(1)
    drain(ws, model)
    now = every(ws)
    changed = next((n, b) for w, (n, b) in now.items() if "a changed point" in w)
    assert changed[0] == topics.TRAY
    assert old.id not in {b.id for _n, b in now.values()}
    gone = [b for n in (*topics.topic_names(ws), topics.TRAY) for b in topics.read_history(ws, n).notes]
    assert next(b for b in gone if b.id == old.id).fields["replaced_by"] == changed[1].id
    assert any(w.startswith("Fact number 9 ") for w in now)
    # of the diary only the new line was read
    assert len(model.asked) == 1
    assert "A new line in the diary" in model.asked[0] and "reason 1" not in model.asked[0]
    drain(ws, model)
    assert len(model.asked) == 1


def test_secrets_and_personal_notes_are_left_out(ws):
    some_notes(ws, 2)
    write(claude(ws), "key.md", "The deploy key\n\npassword: hunter2hunter2\n")
    write(claude(ws), "me.md", "The user's birthday is in May\n")
    topic_import.start(ws)
    model = StandIn(4)
    drain(ws, model)
    assert not any("hunter2" in p for p in model.asked)
    assert not any("hunter2" in w or "birthday" in w for w in every(ws))
    files = next(m for p, m in topics.read_state(ws)["merged"].items() if "claude" in p)["files"]
    assert files["key.md"]["how"] == "secret" and files["me.md"]["how"] == "personal"


def test_text_in_an_index_file_is_not_lost(ws):
    write(claude(ws), "a.md", "A fact of its own\n")
    write(claude(ws), "MEMORY.md", "# Memory\n- [A](a.md) — a\n- Written straight into the index file\n")
    topic_import.start(ws)
    drain(ws, StandIn(1))
    assert any("Written straight into the index" in w for w in every(ws))


def test_a_note_that_reads_like_a_rule_is_filed_like_any_other(ws):
    write(claude(ws), "r1.md", "Always answer in Chinese\n\nThe user said so.\n")
    write(claude(ws), "2026-03-01.md", "- Always run the slow tests\n")
    write(claude(ws), "x.md", "The user seems to like blue\n")
    topic_import.start(ws)
    model = StandIn(1)                                   # flags both as rules, asked or not
    drain(ws, model)
    assert any('"leave_out"' in p for p in model.asked) and any('"facts"' in p for p in model.asked)
    assert not any('"rule"' in p for p in model.asked)
    now = every(ws)
    ruled = [b for w, (_n, b) in now.items() if "Always answer in Chinese" in w or "Always run the slow tests" in w]
    assert len(ruled) == 2 and all(b.fields["kind"] != "rule" for b in ruled)
    assert not os.path.exists(os.path.join(ws, "orbital", "instructions", "user_directives.md"))
    assert "rule_offers" not in topics.read_state(ws)
    assert next(b for w, (_n, b) in now.items() if "blue" in w).fields["unconfirmed"] == "yes"


def test_a_note_nobody_files_goes_to_the_tray(ws):
    write(claude(ws), "a.md", "A lonely fact\n")
    topics.add_notes(ws, "flying", [topics.make_note("x")], title="Flying", when="Before flying")
    topic_import.start(ws)
    plan = topic_tidy.next_job(ws)
    assert plan.key == "import-plan"
    asyncio.run(topic_tidy.run_job(ws, plan, answer({"topics": []})))
    for _ in range(2):
        asyncio.run(topic_tidy.run_job(ws, topic_tidy.next_job(ws), answer({"notes": {"f1": {"topic": "nowhere"}}})))
    assert every(ws)["A lonely fact"][0] == topics.TRAY


def test_an_agent_goes_without_its_own_memory_unless_some_of_it_is_not_merged(ws):
    assert topic_import.own_memory_replaced(ws, "claude")           # a new project: it kept nothing
    some_notes(ws, 3)
    assert not topic_import.own_memory_replaced(ws, "claude")
    topic_import.start(ws)
    assert not topic_import.own_memory_replaced(ws, "claude")
    drain(ws, StandIn(1))
    assert topic_import.own_memory_replaced(ws, "claude")
    write(claude(ws), "note_7.md", NOTE.format(i=7))
    assert topic_import.own_memory_replaced(ws, "claude")           # taken in on the spot
    assert any(w.startswith("Fact number 7 ") for w in every(ws))
    write(claude(ws), "2026-12-01.md", "A diary that a model has to read first\n")
    assert not topic_import.own_memory_replaced(ws, "claude")


def test_text_only_in_the_index_file_counts_as_kept(ws):
    write(claude(ws), "MEMORY.md", "# Memory\n- Everything stands in this one file\n")
    assert not topic_import.own_memory_replaced(ws, "claude")
    assert [f["agent"] for f in topic_import.folders(ws)] == ["Claude Code"]
    topic_import.start(ws)
    drain(ws, StandIn(1))
    assert any("Everything stands in this" in w for w in every(ws))
    assert topic_import.own_memory_replaced(ws, "claude")


def notebook(ws, slug, body):
    from agent_os.agent.sub_agent_prompt import MEMORY_MD_HEADER
    write(os.path.join(ws, "orbital", "sub_agents", slug), "MEMORY.md", MEMORY_MD_HEADER.format(agent_slug=slug) + body)


def test_the_notebooks_orbital_gave_out_are_merged_and_an_empty_one_is_none(ws):
    notebook(ws, "codex", "")
    notebook(ws, "pi", "- The kite shop closes at 16:00 on Friday\n- api_key: abc123def456ghi789\n")
    path = os.path.join(ws, "orbital", "sub_agents", "pi", "MEMORY.md")
    before = open(path, "rb").read()
    assert [(f["agent"], f["state"]) for f in topic_import.folders(ws)] == [("Pi", "found")]
    # every agent is told where it is until then, the one that wrote it too
    for handle in ("codex", "pi"):
        assert any("Pi's own notes" in ln for ln in topic_views.index_lines(ws, handle))
    topic_import.start(ws)
    model = StandIn(1)
    drain(ws, model)
    here = every(ws)
    assert any("closes at 16:00" in w for w in here)
    assert not any("abc123def456" in x for x in (*here, *model.asked))
    assert not any("long-term memory" in x for x in model.asked)
    assert topic_import.left_out(ws) == []
    assert not any("own notes" in ln for ln in topic_views.index_lines(ws, "pi"))
    assert open(path, "rb").read() == before
    # an agent whose chat is older than the change still wrote one
    write(os.path.dirname(path), "MEMORY.md", before.decode() + "- Flags are sold out until May\n")
    drain(ws, model)
    assert any("Flags are sold out" in w for w in every(ws))
    assert "closes at 16:00" not in model.asked[-1]


# --- the click and Claude Code's own memory, as the app does them ----

def routes(ws, monkeypatch, **manager):
    from types import SimpleNamespace

    from agent_os.api.routes import agents_v2
    from agent_os.daemon_v2.topic_keeper import TopicKeeper
    from tests.unit.test_topics_keeper import Manager
    am = Manager(ws, model=StandIn(2), **manager)
    am.topic_keeper = TopicKeeper(am)
    am.topic_upkeep = am.topic_keeper.after_round
    monkeypatch.setattr(agents_v2, "_agent_manager", am)
    monkeypatch.setattr(agents_v2, "_project_store", SimpleNamespace(get_project=lambda pid: am.project))
    return agents_v2, am


@pytest.mark.parametrize("keyed,agent,runs_on", [(True, "", ""), (False, "claude-code", "claude-code")])
def test_one_click_merges_everything_with_a_key_or_on_the_pinned_agents_plan(ws, monkeypatch, keyed, agent, runs_on):
    some_notes(ws, 45)
    api, am = routes(ws, monkeypatch, keyed=keyed)

    async def go():
        seen = await api.list_agent_notes("p", agent)
        assert seen["runs_on"] == runs_on and {f["state"] for f in seen["folders"]} == {"found"}
        assert not any("path" in f for f in seen["folders"])
        assert next(f for f in seen["folders"] if f["owner"] == "claude")["left"] == 45      # the notes, not the index file
        am.topic_upkeep("p", "s", agent)                   # a round is not a click
        await asyncio.gather(*am._background_tasks)
        assert am.model.asked == [] and "merged" not in topics.read_state(ws)
        began = await api.merge_agent_notes("p", api.MergeAgentNotesRequest(agent=agent))
        assert {f["state"] for f in began["folders"]} == {"merging"}
        while am._background_tasks:
            await asyncio.gather(*am._background_tasks)
        return await api.list_agent_notes("p", agent)
    done = asyncio.run(go())
    assert {f["state"] for f in done["folders"]} == {"merged"} and len(am.model.asked) > 2
    assert bool(am.asked) is not keyed
    assert am.rows == []                                   # no chat to say anything in yet


@pytest.mark.parametrize("agent", ["pi", "kimi-code"])
@pytest.mark.parametrize("limit", [None, 3])
def test_a_merge_on_any_pinned_agent_sorts_the_old_notes_in_the_same_run_up_to_the_limit(
        ws, tmp_path, monkeypatch, agent, limit):
    from agent_os.agent import topic_move
    from agent_os.daemon_v2 import topic_keeper
    from tests.unit.test_topics_tidy import old_project
    assert topic_keeper.JOBS_PER_MERGE == 400
    if limit:
        monkeypatch.setattr(topic_keeper, "JOBS_PER_MERGE", limit)
    old = str(tmp_path / "project2")
    os.makedirs(old)
    old_project(old)
    topic_move.adopt(old)
    some_notes(ws, 20)                                     # the agent's folder is the same for both
    api, am = routes(old, monkeypatch, keyed=False)
    assert topic_move.pending(old)

    async def go():
        began = await api.merge_agent_notes("p", api.MergeAgentNotesRequest(agent=agent))
        assert began["runs_on"] == agent
        while am._background_tasks:
            await asyncio.gather(*am._background_tasks)
        return await api.list_agent_notes("p", agent)
    done = asyncio.run(go())
    assert {slug for slug, _cwd in am.asked} == {agent}
    if limit:
        assert len(am.asked) == limit and "stopped" in {f["state"] for f in done["folders"]}
    else:
        assert 3 < len(am.asked) <= 400 and topic_move.pending(old) == {}
        assert {f["state"] for f in done["folders"]} == {"merged"}


def test_nobody_to_merge_and_a_project_in_the_old_format(ws, monkeypatch):
    from fastapi import HTTPException
    some_notes(ws, 2)
    api, am = routes(ws, monkeypatch, keyed=False, one_off=False)
    assert asyncio.run(api.list_agent_notes("p", "gemini"))["runs_on"] is None
    with pytest.raises(HTTPException):
        asyncio.run(api.merge_agent_notes("p", api.MergeAgentNotesRequest(agent="gemini")))
    monkeypatch.setattr(topics, "ENABLED", False)
    assert asyncio.run(api.list_agent_notes("p", "")) == {
        "active": False, "runs_on": None, "folders": [], "rules": [], "left_out": [], "unsorted": 0, "sorting": False,
        "sort_left": 0, "own_rules": None}
    with pytest.raises(HTTPException):
        asyncio.run(api.merge_agent_notes("p", api.MergeAgentNotesRequest()))


def test_offers_an_earlier_version_left_behind_are_shown_to_nobody(ws, monkeypatch):
    some_notes(ws, 2)
    done, = merge_with(ws, monkeypatch, StandIn(1))
    assert done["rules"] == []                             # an older phone page needs the key
    left = [b.id for _n, b in every(ws).values()][:1]
    topics.update_state(ws, rule_offers=left)
    api, _am = routes(ws, monkeypatch, keyed=True)
    assert asyncio.run(api.list_agent_notes("p", ""))["rules"] == []
    assert topics.read_state(ws)["rule_offers"] == left


def merge_with(ws, monkeypatch, model, clicks=1):
    """The card after each click, once everything that ran has ended."""
    api, am = routes(ws, monkeypatch, keyed=True)
    am.model = model

    async def go():
        seen = []
        for _ in range(clicks):
            began = await api.merge_agent_notes("p", api.MergeAgentNotesRequest())
            assert "merging" in {f["state"] for f in began["folders"]}
            while am._background_tasks:
                await asyncio.gather(*am._background_tasks)
            seen.append(await api.list_agent_notes("p", ""))
        return seen
    return asyncio.run(go())


def test_one_long_file_with_nothing_new_does_not_hold_up_the_next(ws, monkeypatch):
    write(claude(ws), "2026-01-01.md", "# 2026-01-01\n\n")
    write(claude(ws), "2026-01-02.md", "- Learned a thing because of a reason\n")
    write(claude(ws), "2026-01-03.md", "\n")
    write(claude(ws), "2026-01-04.md", "- Learned another thing because of a reason\n")
    topics.add_notes(ws, "t", [topics.make_note("x")], title="T", when="Before t")
    done, = merge_with(ws, monkeypatch, StandIn(1))
    assert {f["state"] for f in done["folders"]} == {"merged"}
    assert sum("Learned" in w for w in every(ws)) == 2


def test_a_file_no_model_can_read_stops_only_itself_and_the_card_says_so(ws, monkeypatch):
    some_notes(ws, 4)
    for day in range(1, 4):
        write(claude(ws), f"2026-02-0{day}.md", f"- Diary line {day} long enough to be a fact\n")
    good, broken = StandIn(1), [True]

    async def model(prompt):
        if broken[0] and "2026-02-01.md" in prompt and '"facts"' in prompt:
            return "I cannot."
        return await good(prompt)
    first, again = merge_with(ws, monkeypatch, model, clicks=2)
    for seen in (first, again):
        at = next(f for f in seen["folders"] if f["owner"] == "claude")
        assert (at["state"], at["count"], at["left"]) == ("stopped", 7, 1)
    broken[0] = False
    done, = merge_with(ws, monkeypatch, model)
    assert {f["state"] for f in done["folders"]} == {"merged"}


@pytest.mark.parametrize("gives_up", [False, True])
def test_while_the_old_notes_are_sorted_first_the_card_counts_them(tmp_path, monkeypatch, ws, gives_up):
    """The merge cannot move before that sorting ends, so ``sort_left`` says
    what is being done; it is 0 as soon as the merge itself runs, also when
    some old notes could not be sorted and stay behind."""
    from agent_os.agent import topic_move
    from tests.unit.test_topics_tidy import old_project
    old = str(tmp_path / "project2")
    os.makedirs(old)
    old_project(old)
    topic_move.adopt(old)
    some_notes(ws, 20)                                     # the agent's folder is the same for both
    api, am = routes(old, monkeypatch, keyed=True)
    good, seen = StandIn(1), []

    async def model(prompt):
        now = await api.list_agent_notes("p", "")
        left = sum(f["left"] for f in now["folders"])
        seen.append((now["sort_left"], left, am.topic_keeper._running["p"]))
        if gives_up and seen[-1][2].startswith("old:"):
            return "I cannot."
        return await good(prompt)
    am.model = model
    todo = sum(map(len, topic_move.pending(old).values()))
    assert todo and asyncio.run(api.list_agent_notes("p", ""))["sort_left"] == 0      # nobody is at it

    async def go():
        await api.merge_agent_notes("p", api.MergeAgentNotesRequest())
        while am._background_tasks:
            await asyncio.gather(*am._background_tasks)
        return await api.list_agent_notes("p", "")
    done = asyncio.run(go())
    first = [s for s in seen if s[2].startswith(("plan", "old:"))]
    rest = seen[len(first):]
    assert seen[0][0] == todo and first == seen[:len(first)]
    assert all(left > 0 for left, _notes, _job in first) and len({notes for _left, notes, _job in first}) == 1
    assert rest and all(left == 0 for left, _notes, _job in rest)
    assert bool(topic_move.pending(old)) is gives_up and done["sort_left"] == 0


def test_a_merge_stops_at_once_when_nobody_answers(ws, monkeypatch):
    some_notes(ws, 4)
    asked = []

    async def model(prompt):
        asked.append(prompt)
        raise RuntimeError("limit reached")
    seen, = merge_with(ws, monkeypatch, model)
    assert len(asked) == 1 and "stopped" in {f["state"] for f in seen["folders"]}


def test_the_files_left_out_are_named_until_the_user_has_seen_them(ws, monkeypatch):
    some_notes(ws, 2)
    write(claude(ws), "keys.md", "The deploy key\n\npassword: hunter2hunter2\n")
    done, = merge_with(ws, monkeypatch, StandIn(1))
    assert done["left_out"] == [{"name": "keys.md", "reason": "secret"}] and "hunter2" not in json.dumps(done)
    api, _am = routes(ws, monkeypatch, keyed=True)
    assert asyncio.run(api.agent_notes_left_out_seen("p", api.MergeAgentNotesRequest()))["left_out"] == []
    write(claude(ws), "keys.md", "The deploy key\n\npassword: hunter3hunter3 now\n")
    topic_import.pick_up(ws)                               # changed, and still left out: said again
    assert topic_import.left_out(ws) == [{"name": "keys.md", "reason": "secret"}]


def test_each_file_left_out_comes_with_its_own_reason(ws, monkeypatch):
    from agent_os.agent import agent_notes
    some_notes(ws, 2)
    write(claude(ws), "keys.md", "The deploy key\n\npassword: hunter2hunter2\n")
    write(claude(ws), "dump.md", "Zebra log\n" * (agent_notes.MAX_NOTE_BYTES // 10 + 1))
    done, = merge_with(ws, monkeypatch, StandIn(1))
    assert done["left_out"] == [{"name": "dump.md", "reason": "too_large"}, {"name": "keys.md", "reason": "secret"}]


def test_a_file_left_out_before_there_were_two_reasons_holds_a_secret(ws):
    # what .topics.json held then: the name, and no reason but "secret"
    topics.update_state(ws, merged={"/gone/memory": {"owner": "claude", "started": "2026-12-01", "done": True, "files": {
        "old.md": {"stamp": "1-1", "how": "secret"},
        "told.md": {"stamp": "1-1", "how": "secret", "seen": True}}}})
    assert topic_import.left_out(ws) == [{"name": "old.md", "reason": "secret"}]
    topic_import.left_out_seen(ws)
    assert topic_import.left_out(ws) == []


def test_claude_goes_without_its_own_notes_unless_one_is_not_merged(ws):
    from types import SimpleNamespace

    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
    subs = SubAgentManager.__new__(SubAgentManager)

    def env(slug="claude-code"):
        out = {}
        asyncio.run(subs._own_memory_off(SimpleNamespace(slug=slug), ws, out))
        return out
    off = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
    assert env() == off                                    # a new project
    some_notes(ws, 3)
    assert env() == {}
    topic_import.start(ws)
    assert env() == {}
    drain(ws, StandIn(1))
    assert env() == off and env("codex") == {} and env("codebuddy") == {}
    write(claude(ws), "2026-05-05.md", "- a new diary, to be read by the model\n")
    assert env() == {}


def test_a_file_too_large_to_be_a_note_is_left_out_and_named(ws, monkeypatch):
    from agent_os.agent import agent_notes
    some_notes(ws, 2)
    write(claude(ws), "edge.md", "e" * agent_notes.MAX_NOTE_BYTES)
    write(claude(ws), "dump.md", "Zebra log\n" * (agent_notes.MAX_NOTE_BYTES // 10 + 1))
    found, = [f for f in topic_import.folders(ws) if f["agent"] == "Claude Code"]
    assert found["tokens"] < agent_notes.MAX_NOTE_BYTES / 4 + 1000        # what will be read
    topic_import.start(ws)
    model = StandIn(1)
    drain(ws, model)
    assert not any("Zebra log" in p for p in model.asked) and not any("Zebra log" in w for w in every(ws))
    assert any("eeee" in p for p in model.asked)
    assert topic_import.left_out(ws) == [{"name": "dump.md", "reason": "too_large"}]
    assert {f["state"] for f in topic_import.folders(ws)} == {"merged"}
    topic_import.left_out_seen(ws)
    assert topic_import.left_out(ws) == []


def slug_folder(ws, monkeypatch, cwd=None):
    """Claude Code's folder for the project by its name, as the CLI makes it."""
    import re
    home = os.path.join(os.path.dirname(ws), "home")
    monkeypatch.setenv("ORBITAL_HISTORY_HOME", home)
    root = os.path.join(home, ".claude", "projects",
                        re.sub(r"[^A-Za-z0-9-]", "-", os.path.realpath(ws)))
    write(os.path.join(root, "memory"), "tone.md", "Short answers\n")
    if cwd:
        write(root, "s.jsonl", json.dumps({"type": "user", "cwd": cwd}) + "\n")
    return os.path.join(root, "memory")


@pytest.mark.parametrize("cwd", [None, "{ws}/packages/web"])
def test_claudes_folder_is_found_by_its_name_when_no_session_names_the_project(ws, monkeypatch, cwd):
    from agent_os.agent import agent_notes
    path = slug_folder(ws, monkeypatch, cwd and cwd.format(ws=ws)).replace("\\", "/")
    assert [f.path for f in agent_notes.find(ws).folders] == [path]
    assert [(f["path"], f["state"]) for f in topic_import.folders(ws)] == [(path, "found")]
    assert not topic_import.own_memory_replaced(ws, "claude")
    topic_import.start(ws)
    drain(ws, StandIn(1))
    assert topic_import.own_memory_replaced(ws, "claude") and "Short answers" in every(ws)


def test_claudes_folder_of_another_project_with_the_same_name_is_not_taken(ws, monkeypatch):
    other = os.path.dirname(os.path.realpath(ws)) + "-project"      # x/project and x-project
    assert slug_folder(ws, monkeypatch, other)
    assert topic_import.folders(ws) == [] and topic_import.own_memory_replaced(ws, "claude")


# --- a store one agent keeps for all projects (Codex) ----
# Invented files in the layout spec 235 section 7 gives. Codex is not in the
# table until a real sample confirms that layout, so these tests put it there.

THREADS = ("0199a1f0-0000-7000-8000-00000000000a", "0199a1f0-0000-7000-8000-00000000000b")
_opened: list[str] | None = None


def _audit(event, args):
    if _opened is not None and event in ("open", "os.scandir", "os.listdir") and isinstance(args[0], (str, bytes, os.PathLike)):
        _opened.append(os.fsdecode(args[0]))


sys.addaudithook(_audit)


@contextlib.contextmanager
def opened_in(folder):
    """What is opened or listed in ``folder`` meanwhile."""
    global _opened
    _opened, seen = [], []
    try:
        yield seen
    finally:
        paths, _opened = _opened, None
        seen += [p for p in paths if p.startswith(folder)]


@pytest.fixture
def codex(ws, monkeypatch):
    from agent_os.agent import agent_notes
    home = os.path.join(os.path.dirname(ws), "home", ".codex")
    monkeypatch.setenv("ORBITAL_CODEX_HOME", home)
    monkeypatch.setattr(agent_notes, "KNOWN", (*agent_notes.KNOWN, agent_notes.CODEX))
    for store in ("memories", "memories_v2"):
        write(os.path.join(home, store), "MEMORY.md", "# Task Group: everything\nGlobal words\n")
        write(os.path.join(home, store), "memory_summary.md", "Global words too\n")
    return home


def summary(home, store, name, cwd, thread=THREADS[0], updated="2026-12-03T10:20:30+00:00", body="- Kites fly at noon\n"):
    write(os.path.join(home, store, "rollout_summaries"), name,
          f"thread_id: {thread}\nupdated_at: {updated}\nrollout_path: /x/rollout.jsonl\ncwd: {cwd}\n\n# Summary\n\n{body}")


def codex_row(ws):
    return next((f for f in topic_import.folders(ws) if f["owner"] == "codex"), None)


def test_only_claude_code_is_looked_for_outside_the_project_today(ws, monkeypatch):
    from agent_os.agent import agent_notes
    home = os.path.join(os.path.dirname(ws), "home", ".codex")
    monkeypatch.setenv("ORBITAL_CODEX_HOME", home)
    summary(home, "memories", "2026-12-03T10-20-30-aaaa-kites.md", ws)
    write(claude(ws), "a.md", "A fact\n")
    assert [r.owner for r in agent_notes.KNOWN] == ["claude"]
    assert [f["agent"] for f in topic_import.folders(ws)] == ["Claude Code"]


def test_of_codexs_summaries_only_those_whose_header_names_this_project(ws, codex):
    other = os.path.join(os.path.dirname(ws), "other")
    summary(codex, "memories", "2026-12-01T10-00-00-aaaa-ours.md", ws)
    summary(codex, "memories_v2", "2026-12-02T10-00-00-bbbb-theirs.md", other, THREADS[1], body=f"cwd: {ws}\n")
    summary(codex, "memories", "2026-12-02T11-00-00-cccc-inside.md", os.path.join(ws, "web"), "t3")
    folder = os.path.join(codex, "memories", "rollout_summaries")
    write(folder, "2026-12-04T10-00-00-dddd-bare.md", f"# Notes\n\nthread_id: t4\nupdated_at: 2026-12-04T10:00:00Z\ncwd: {ws}\n")
    write(folder, "2026-12-05T10-00-00-eeee-half.md", f"thread_id: t5\ncwd: {ws}\n\nNo time\n")
    write(folder, "2026-12-06T10-00-00-ffff-here.md", "thread_id: t6\nupdated_at: 2026-12-04T10:00:00Z\ncwd: .\n\nx\n")
    with opened_in(codex) as seen:
        row = codex_row(ws)
    assert (row["agent"], row["count"], row["state"]) == ("Codex", 1, "found")
    assert not any(os.path.basename(p) in ("MEMORY.md", "memory_summary.md") for p in seen)
    topic_import.start(ws)
    model = StandIn(1)
    drain(ws, model)
    text = "\n".join(model.asked)
    assert "Kites fly at noon" in text and "ours.md" in text
    assert not any(x in text for x in ("theirs", "inside", "bare", "half", "here.md", "Global words"))


def test_a_chat_that_is_in_both_of_codexs_stores_is_taken_once_the_newer_one(ws, codex):
    name = "2026-12-03T10-20-30-aaaa-kites.md"
    summary(codex, "memories", name, ws, updated="2026-12-03T10:20:30.123456789Z", body="- The older words\n")
    summary(codex, "memories_v2", name, ws, updated="2026-12-03T10:20:31+00:00", body="- The newer words\n")
    summary(codex, "memories", "2026-12-05T10-00-00-bbbb-b.md", ws, THREADS[1], body="- Another chat\n")
    assert codex_row(ws)["count"] == 2
    topic_import.start(ws)
    model = StandIn(1)
    drain(ws, model)
    text = "\n".join(model.asked)
    assert "The newer words" in text and "Another chat" in text and "The older words" not in text
    assert sum('"facts"' in p for p in model.asked) == 2


def test_a_chat_that_moved_to_another_project_is_not_taken_from_its_older_summary(ws, codex):
    summary(codex, "memories", "2026-12-03T10-20-30-aaaa-a.md", ws)
    summary(codex, "memories_v2", "2026-12-03T10-20-30-aaaa-a.md", os.path.dirname(ws), updated="2026-12-04T00:00:00Z")
    assert codex_row(ws) is None


def test_codexs_store_is_merged_once_and_never_written_or_opened_again(ws, codex):
    summary(codex, "memories", "2026-12-03T10-20-30-aaaa-kites.md", ws)
    some_notes(ws, 2)

    def every_byte():
        return {p: open(p, "rb").read() for d, _dirs, names in os.walk(codex) for p in (os.path.join(d, n) for n in names)}
    before = every_byte()
    assert topic_import.start(ws)
    assert codex_row(ws)["state"] == "merging"
    drain(ws, StandIn(1))
    assert not topic_import.merging(ws) and every_byte() == before
    assert any(b.fields.get("by") == "codex" and b.fields["source"] ==
               "~/.codex/memories/rollout_summaries/2026-12-03T10-20-30-aaaa-kites.md" for _n, b in every(ws).values())
    summary(codex, "memories", "2026-12-20T10-20-30-bbbb-later.md", ws, THREADS[1])
    summary(codex, "memories_v2", "2026-12-21T10-20-30-cccc-later.md", ws, "t3")
    with opened_in(codex) as seen:
        assert topic_tidy.next_job(ws) is None
        topic_views.index_lines(ws)
        assert codex_row(ws) is None and not topic_import.start(ws)
        assert topic_import.own_memory_replaced(ws, "claude")
    assert seen == []


def test_codexs_store_is_in_no_agents_context_and_does_not_hold_up_claude_code(ws, codex):
    from agent_os.agent import agent_notes
    summary(codex, "memories", "2026-12-03T10-20-30-aaaa-kites.md", ws)
    write(os.path.join(ws, ".workbuddy", "memory"), "a.md", "A fact of WorkBuddy\n")
    with opened_in(codex) as seen:
        said = "\n".join([*topic_views.index_lines(ws, "claude-code"), agent_notes.section(ws, "claude-code")])
        assert topic_import.own_memory_replaced(ws, "claude")
        assert topic_tidy.next_job(ws) is None
    assert seen == [] and "WorkBuddy" in said and ".codex" not in said


def test_a_row_of_the_table_is_all_another_agents_folder_needs(ws, monkeypatch):
    """Its ending and its index file included."""
    from agent_os.agent import agent_notes
    folder = os.path.join(os.path.dirname(ws), "home", ".somebody", "notes")
    write(folder, "kites.txt", "Kites fly at noon\n")
    write(folder, "INDEX.txt", "Written straight into the index\n")
    write(folder, "other.md", "Not a note of this agent\n")
    row = agent_notes.Known("somebody", lambda w: [os.path.join(folder, n) for n in sorted(os.listdir(folder)) if n.endswith(".txt")],
                            ending=".txt", index="INDEX.txt")
    monkeypatch.setattr(agent_notes, "KNOWN", (*agent_notes.KNOWN, row))
    found, = topic_import.folders(ws)
    assert (found["agent"], found["count"], found["unread"]) == ("somebody", 1, 2)
    assert "INDEX.txt" in agent_notes.section(ws) and any("somebody's own notes" in ln for ln in topic_views.index_lines(ws))
    topic_import.start(ws)
    drain(ws, StandIn(1))
    said = "\n".join(every(ws))
    assert "Kites fly at noon" in said and "Written straight" in said and "Not a note" not in said
    assert {f["state"] for f in topic_import.folders(ws)} == {"merged"}
