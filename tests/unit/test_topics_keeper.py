"""Who runs the upkeep of topic pages, when, and what the user sees
(agent_os/daemon_v2/topic_keeper.py)."""
import asyncio
import os
from types import SimpleNamespace

import pytest

from agent_os.agent import asks, memory_editor, topic_move, topic_tidy, topics
from agent_os.agent.providers.types import TokenUsage
from agent_os.budget.ledger import ledger_path
from agent_os.daemon_v2 import topic_keeper
from agent_os.daemon_v2.topic_keeper import TopicKeeper
from tests.unit.test_topics_tidy import all_words, assert_nothing_lost, big_topic, clock, get, old_project, put, started
from tests.unit.topic_standin import StandIn


@pytest.fixture(autouse=True)
def switched_on(monkeypatch):
    monkeypatch.setattr(topics, "ENABLED", True)


class Manager:
    """The parts of AgentManager and SubAgentManager the keeper uses."""

    def __init__(self, ws, *, keyed, model, one_off=True, scratch=False, limit=None):
        self.project = {"project_id": "p", "workspace": ws, "is_scratch": scratch, "import_scan_lang": "en"}
        self._project_store = SimpleNamespace(get_project=lambda pid: self.project)
        self._background_tasks = set()
        self.keyed, self.model, self.limit = keyed, model, limit
        self.rows, self.asked = [], []
        self._sub_agent_manager = SimpleNamespace(
            can_ask_once=lambda slug: one_off, ask_once=self._ask_once,
            _registry=SimpleNamespace(get=lambda slug: SimpleNamespace(name="Claude Code")))

    async def _ask_once(self, slug, prompt, *, cwd):
        self.asked.append((slug, cwd))
        return await self.model(prompt)

    def user_file_paths(self):
        return "", ""

    def manager_ready(self, pid):
        return self.keyed

    async def _abuild_agent_config_from_project(self, pid):
        return None

    def _build_llm_providers(self, config):
        async def complete(messages):
            return SimpleNamespace(text=await self.model(messages[0]["content"]),
                                   usage=TokenUsage(1000, 10))
        return SimpleNamespace(complete=complete, provider="custom", model="stand-in", sdk="openai"), [], None, None

    def build_budget_config(self, pid):
        return {"budget_limit_usd": self.limit, "budget_period": "total", "fx_rates": {}}

    async def persist_mention_message(self, pid, sid, row):
        self.rows.append(row)
        return sid


def rounds(am, n=1, handle=""):
    async def go():
        keeper = TopicKeeper(am)
        for _ in range(n):
            keeper.after_round("p", "s", handle)
            while am._background_tasks:
                await asyncio.gather(*am._background_tasks)
    asyncio.run(go())


def test_with_a_key_the_old_notes_are_sorted_in_one_go_and_said_once(tmp_path):
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    notes = all_words(ws)
    am = Manager(ws, keyed=True, model=StandIn(1))
    rounds(am, 3)
    assert topic_move.pending(ws) == {} and am.asked == []
    assert_nothing_lost(ws, notes)
    assert len(am.rows) == 1
    row = am.rows[0]
    assert row["_kind"] == "memory_tidy" and row["_meta"]["outcome"] == "topics_started"
    assert row["_meta"]["backup"] in row["content"]
    assert os.path.isfile(os.path.join(ws, row["_meta"]["backup"], "LESSONS.md"))
    with open(ledger_path(ws), encoding="utf-8") as f:
        assert len(f.readlines()) == len(am.model.asked)
    assert not memory_editor.is_running(ws)


def test_without_a_key_the_pinned_agent_does_one_job_per_round_away_from_the_project(tmp_path):
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    model = StandIn(1)
    am = Manager(ws, keyed=False, model=model)
    rounds(am, 1, "claude-code")
    assert len(am.asked) == 1 and len(model.asked) == 1
    slug, cwd = am.asked[0]
    assert slug == "claude-code" and not cwd.startswith(ws)
    rounds(am, 1, "claude-code:2")
    assert len(am.asked) == 2
    assert topic_move.pending(ws)


@pytest.mark.parametrize("handle,one_off", [("", True), ("gemini", False)])
def test_without_a_key_nothing_runs_when_no_agent_can_answer_quietly(tmp_path, handle, one_off):
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    am = Manager(ws, keyed=False, model=StandIn(1), one_off=one_off)
    rounds(am, 2, handle)
    assert am.asked == [] and am.rows == []


def test_nothing_runs_in_quick_tasks_or_a_project_that_did_not_change(tmp_path):
    ws = str(tmp_path)
    old_project(ws)
    am = Manager(ws, keyed=True, model=StandIn(1))
    rounds(am)                                            # not adopted
    topic_move.adopt(ws)
    am.project["is_scratch"] = True
    rounds(am)
    assert am.model.asked == []


def test_a_failure_waits_and_a_reached_budget_stops(tmp_path, monkeypatch):
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)

    async def out_of_quota(_prompt):
        raise RuntimeError("limit reached")
    am = Manager(ws, keyed=False, model=out_of_quota)
    before = all_words(ws)
    rounds(am, 3, "codex")
    assert len(am.asked) == 1                             # then it waits
    assert all_words(ws) == before
    topics.update_state(ws, pause_until=None)
    am = Manager(ws, keyed=True, model=StandIn(1))
    monkeypatch.setattr(TopicKeeper, "_over_budget", lambda *a: True)
    rounds(am)
    assert am.model.asked == []


@pytest.mark.parametrize("keyed", [True, False])
def test_one_job_that_never_gets_a_usable_answer_holds_up_no_other(tmp_path, monkeypatch, keyed):
    """Eight days; the topic whose division fails gets a note in every round."""
    ws, now = started(str(tmp_path)), clock(monkeypatch)
    big_topic(ws, monkeypatch, 14)
    divides, compares = [], []

    async def model(prompt):
        if '"stays"' in prompt:
            divides.append(now[0])
            return '{"stays": {}, "move": []}'
        compares.append(prompt.split('The topic "')[1].split('"')[0])
        return '{"replaced": [], "repeated": [], "disagree": [], "when": ""}'
    am = Manager(ws, keyed=keyed, model=model)
    for n in range(32):
        for name in ("big", "ci", "docs"):
            topics.add_notes(ws, name, [topics.make_note(f"Learned {n} about {name}")], title=name.title(), when=f"Before {name}")
        rounds(am, 1, "" if keyed else "claude-code")
        assert not topic_tidy.paused(ws)
        now[0] += 6 * 3600
    assert all(sum(t <= x < t + topic_tidy.GIVE_UP_S for x in divides) <= topic_tidy.GIVE_UP_AFTER for t in divides)
    assert len(divides) == topic_tidy.GIVE_UP_AFTER + 1              # and once more after a week
    assert min(compares.count(name) for name in ("Big", "Ci", "Docs")) >= (6 if keyed else 5)       # 32 notes, 5 at a time


def test_a_used_up_plan_pauses_the_project(tmp_path):
    """Both transports report the limit on the side and return this text."""
    ws = started(str(tmp_path))
    topics.add_notes(ws, "ci", [topics.make_note(f"Fact {k}") for k in range(5)], title="CI", when="Before CI")

    async def used_up(_prompt):
        return "(no response)"
    am = Manager(ws, keyed=False, model=used_up)
    rounds(am, 3, "claude-code")
    assert len(am.asked) == 1 and topic_tidy.paused(ws)
    assert "bad" not in topics.read_state(ws)["failed"]["compare:ci"]


def test_a_model_that_answers_nothing_usable_ends_the_run(tmp_path, monkeypatch):
    ws = started(str(tmp_path))
    for i in range(5):
        topics.add_notes(ws, f"t{i}", [topics.make_note(f"Fact {i}.{k}") for k in range(5)], title=f"T{i}", when=f"Before {i}")

    async def model(_prompt):
        asked.append(1)
        return "no"
    asked = []
    rounds(Manager(ws, keyed=True, model=model))
    assert len(asked) == topic_keeper.MAX_FAILURES


def test_the_question_for_a_very_large_project_is_asked_once(tmp_path, monkeypatch):
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    monkeypatch.setattr(topic_tidy, "ASK_FIRST_TOKENS", 100)
    am = Manager(ws, keyed=False, model=StandIn(1))
    rounds(am, 3, "claude-code")
    # An ask of the project (the To-do page), written into no conversation.
    assert am.asked == [] and am.rows == []
    ask = [a for a in asks.read_asks(os.path.join(ws, "orbital")) if a.is_open][0]
    assert len([a for a in asks.read_asks(os.path.join(ws, "orbital"))]) == 1
    assert "your Claude Code plan" in ask.text and ask.options == ("Sort them", "Leave them")
    assert not topic_keeper.answered(ws, "other", "Sort them")
    assert not topic_keeper.answered(ws, ask.id, "What does that mean?")
    assert topic_keeper.answered(ws, ask.id, "Leave them")
    rounds(am, 2, "claude-code")
    assert am.asked == [] and am.rows == []
    assert topic_keeper.answered(ws, ask.id.upper(), "sort them")
    rounds(am, 1, "claude-code")
    assert len(am.asked) == 1


def test_a_yes_on_the_to_do_page_starts_the_sorting_with_no_conversation(tmp_path, monkeypatch):
    from agent_os.api.routes import workbench
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    monkeypatch.setattr(topic_tidy, "ASK_FIRST_TOKENS", 100)
    am = Manager(ws, keyed=True, model=StandIn(1))
    am.topic_keeper = TopicKeeper(am)
    am.topic_upkeep = am.topic_keeper.after_round
    monkeypatch.setattr(workbench, "_project_store", am._project_store)
    monkeypatch.setattr(workbench, "_agent_manager", am)
    rounds(am)
    orbital = os.path.join(ws, "orbital")
    ask = [a for a in asks.read_asks(orbital) if a.is_open][0]
    was = all_words(ws)

    async def answer():
        out = await workbench.answer_ask("p", ask.id, workbench.AnswerRequest(answer="Sort them"))
        while am._background_tasks:
            await asyncio.gather(*am._background_tasks)
        return out
    assert asyncio.run(answer()) == {"status": "ok", "closed": True}
    closed = {a.id: a for a in asks.read_asks(orbital)}[ask.id]
    assert not closed.is_open and closed.closed_by == "answer"
    assert topic_move.pending(ws) == {} and am.model.asked
    # Started with no conversation: nothing is written into one.
    assert am.rows == []
    assert_nothing_lost(ws, was)


@pytest.mark.parametrize("close", [
    lambda o, i: asks.append_event(o, "dropped", i, ""),                       # Not needed
    lambda o, i: asks.append_event(o, "done", i, ""),                          # Done
    lambda o, i: None,                                                         # Later: it only leaves the composer
    lambda o, i: asks.append_event(o, "done", i, "maybe next week", by="answer"),
    "Leave them",
])
def test_every_way_to_close_the_question_means_not_now(tmp_path, monkeypatch, close):
    from agent_os.api.routes import agents_v2 as api, workbench
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    monkeypatch.setattr(topic_tidy, "ASK_FIRST_TOKENS", 100)
    am = Manager(ws, keyed=True, model=StandIn(1))
    am.topic_keeper = TopicKeeper(am)
    am.topic_upkeep = am.topic_keeper.after_round
    for module in (api, workbench):
        monkeypatch.setattr(module, "_project_store", am._project_store)
    monkeypatch.setattr(api, "_agent_manager", am)
    rounds(am)
    orbital = os.path.join(ws, "orbital")
    ask = [a for a in asks.read_asks(orbital) if a.is_open][0]
    if isinstance(close, str):
        assert topic_keeper.answered(ws, ask.id, close)
    else:
        close(orbital, ask.id)
        assert not topic_keeper.answered(ws, ask.id, "maybe next week")
    monkeypatch.setattr(topic_tidy, "ASK_FIRST_TOKENS", 10**9)      # not even when it is small by now
    rounds(am, 2)
    assert am.model.asked == [] and am.rows == []
    was = all_words(ws)

    async def later():
        seen = await api.list_agent_notes("p", "")
        assert seen["unsorted"] > 100 and not seen["sorting"]
        began = await api.sort_old_notes("p", api.MergeAgentNotesRequest())
        assert began["unsorted"] == 0 and began["sorting"]
        while am._background_tasks:
            await asyncio.gather(*am._background_tasks)
        return await api.list_agent_notes("p", "")
    done = asyncio.run(later())
    assert topic_move.pending(ws) == {} and not done["sorting"] and done["unsorted"] == 0
    assert_nothing_lost(ws, was)
    assert not [a for a in asks.read_asks(orbital) if a.is_open]


def rules_project(ws, n=120):
    topic_move.adopt(ws)
    topics.add_notes(ws, "releasing", [topics.make_note("x")], title="Releasing", when="Before a release")
    put(ws, "instructions/user_directives.md", "# Rules\n\n" + "".join(
        f"- Rule number {i}: {'tag only on Tuesday' if i == 2 else 'be kind'} " + "word " * 40 + "\n" for i in range(1, n + 1)))


def wired(monkeypatch, am):
    from agent_os.api.routes import agents_v2 as api
    am.topic_keeper = TopicKeeper(am)
    am.topic_upkeep = am.topic_keeper.after_round
    monkeypatch.setattr(api, "_project_store", am._project_store)
    monkeypatch.setattr(api, "_agent_manager", am)
    return api


async def settled(am):
    while am._background_tasks:
        await asyncio.gather(*am._background_tasks)


@pytest.mark.parametrize("keyed", [True, False])
def test_long_rules_open_no_question_and_only_the_click_starts_the_clean_up(tmp_path, monkeypatch, keyed):
    ws = str(tmp_path)
    rules_project(ws)
    was = get(ws, "instructions/user_directives.md")
    asked = []

    async def model(prompt):
        asked.append(prompt)
        return '{"move": {"2": "releasing", "3": "no-such", "999": "releasing"}, "repeated": []}'
    am = Manager(ws, keyed=keyed, model=model)
    agent = "" if keyed else "claude-code"
    api = wired(monkeypatch, am)
    rounds(am, 3, agent)
    assert asked == [] and am.rows == [] and not asks.read_asks(os.path.join(ws, "orbital"))

    async def go():
        seen = await api.list_agent_notes("p", agent)
        assert seen["own_rules"]["state"] == "hint" and seen["own_rules"]["tokens"] > 5000 and asked == []
        began = await api.clean_up_rules("p", api.MergeAgentNotesRequest(agent=agent))
        assert began["own_rules"]["state"] == "cleaning"
        await settled(am)
        done = (await api.list_agent_notes("p", agent))["own_rules"]
        assert done["state"] == "done" and done["moved"] == [{"topic": "Releasing", "count": 1}]
        return (await api.clean_up_rules_seen("p", api.MergeAgentNotesRequest(agent=agent)))["own_rules"]
    assert asyncio.run(go())["state"] == ""                       # still long, and not offered again
    rounds(am, 2, agent)
    assert len(asked) == 1 and am.rows == []
    now = get(ws, "instructions/user_directives.md")
    line = next(ln for ln in was.split("\n") if "Tuesday" in ln)
    assert now == was.replace(line + "\n", "")
    b = topics.read_page(ws, "releasing").notes[0]
    assert b.fields["kind"] == "rule" and "- " + b.text == line.rstrip()


def test_a_clean_up_that_fails_says_so_and_waits_for_the_next_click(tmp_path, monkeypatch):
    ws = str(tmp_path)
    rules_project(ws)
    was = get(ws, "instructions/user_directives.md")
    asked = []

    async def model(prompt):
        asked.append(prompt)
        raise RuntimeError("limit reached")
    am = Manager(ws, keyed=False, model=model)
    api = wired(monkeypatch, am)

    async def click():
        await api.clean_up_rules("p", api.MergeAgentNotesRequest(agent="codex"))
        await settled(am)
        return (await api.list_agent_notes("p", "codex"))["own_rules"]["state"]
    for n in range(1, 6):                                    # also after the third time
        assert asyncio.run(click()) == "failed" and len(asked) == n
        topics.update_state(ws, pause_until=None)
        rounds(am, 2, "codex")
        assert len(asked) == n
    assert get(ws, "instructions/user_directives.md") == was
    # Nobody who could do it: no click is taken.
    am._sub_agent_manager.can_ask_once = lambda slug: False

    async def nobody():
        assert (await api.list_agent_notes("p", "gemini"))["runs_on"] is None
        with pytest.raises(api.HTTPException) as e:
            await api.clean_up_rules("p", api.MergeAgentNotesRequest(agent="gemini"))
        return e.value.status_code
    assert asyncio.run(nobody()) == 409


def test_a_click_while_another_job_runs_is_done_after_it(tmp_path, monkeypatch):
    ws = str(tmp_path)
    rules_project(ws)
    topics.add_notes(ws, topics.TRAY, [topics.make_note(f"Note {i}") for i in range(12)])
    kinds = []
    am = Manager(ws, keyed=False, model=None)
    api = wired(monkeypatch, am)

    async def model(prompt):
        kinds.append("rules" if '"repeated": [[' in prompt else "other")
        if len(kinds) == 1:
            await api.clean_up_rules("p", api.MergeAgentNotesRequest(agent="codex"))
            return '{"notes": {}}'
        return '{"move": {}, "repeated": []}'
    am.model = model

    async def go():
        am.topic_keeper.after_round("p", "s", "codex")
        await settled(am)
    asyncio.run(go())
    assert kinds == ["other", "rules"]


def test_the_old_tidy_pass_leaves_a_topic_project_to_the_new_one(tmp_path):
    from agent_os.agent.workspace_files import WorkspaceFileManager, run_session_end_routine
    ws = str(tmp_path)
    old_project(ws)
    topic_move.adopt(ws)
    put(ws, "INDEX.md", get(ws, "INDEX.md") + "".join(f"- `f{i}/` — folder number {i} of many\n" for i in range(400)))
    topics.reconcile(ws)
    files = ("INDEX.md", "DECISIONS.md", "LESSONS.md", "LESSONS_ARCHIVE.md")
    was = {f: get(ws, f) for f in files}

    async def run_turn(_text):
        raise AssertionError("no Memory session here")
    out = asyncio.run(run_session_end_routine(
        None, None, WorkspaceFileManager(ws), session_uuid="u", bypass_idempotency=True,
        force=True, run_turn=run_turn))
    assert out == "not_needed"
    assert {f: get(ws, f) for f in files} == was
    # status still ages by the old rule, and nothing else is touched
    put(ws, "PROJECT_STATE.md", "# STATE\n\n" + "".join(
        f"- Work item {i} " + "word " * 60 + f"\n  <!--mem id:w{i} created:2026-01-01 touched:2026-01-{1 + i % 28:02}-->\n"
        for i in range(400)))
    out = asyncio.run(run_session_end_routine(
        None, None, WorkspaceFileManager(ws), session_uuid="u", bypass_idempotency=True))
    assert out == "trimmed"
    assert {f: get(ws, f) for f in files[1:]} == {f: was[f] for f in files[1:]}
    assert "PROJECT_STATE_ARCHIVE.md" in get(ws, "INDEX.md")
    assert "- `f399/` — folder number 399 of many" in get(ws, "INDEX.md")


def test_first_use_happens_once_and_later_starts_take_in_old_writes(tmp_path, monkeypatch):
    ws = str(tmp_path)
    old_project(ws)
    monkeypatch.setattr(topics, "ENABLED", False)
    topic_move.first_use(ws)
    assert not os.path.exists(os.path.join(ws, "orbital", topics.STATE_FILENAME))
    monkeypatch.setattr(topics, "ENABLED", True)
    topic_move.first_use(ws)
    assert topics.active(ws)
    asyncio.run(_drain(ws))
    put(ws, "LESSONS.md", "- From an older Orbital\n")
    topic_move.first_use(ws)                             # same run: looked at after the round
    assert topics.read_page(ws, topics.TRAY).notes == [] or "older Orbital" not in get(ws, "topics/_tray.md")
    monkeypatch.setattr(topic_move, "_used", set())      # Orbital restarted
    topic_move.first_use(ws)
    assert "From an older Orbital" in get(ws, "topics/_tray.md")


async def _drain(ws):
    model = StandIn(3)
    while (job := topic_tidy.next_job(ws)) is not None:
        await topic_tidy.run_job(ws, job, model)
