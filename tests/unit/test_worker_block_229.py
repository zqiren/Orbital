# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 229 step 3: one context block for every agent.

A worker gets everything Orbital tells it in its message, once: the keep
sentence, its working rules, the user's rules, the index, the status, the
skills and the other agents, inside one wrapper. No transport carries any of
it as a system prompt, and nothing is sent again to guard against compaction.
Orbital's own agent keeps its placement and shows the same four shared parts.
"""

from __future__ import annotations

import functools
import json
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_os.agent import skills as skills_mod
from agent_os.agent import sub_agent_prompt, topic_views, topics
from agent_os.agent.session import Session, _derive_name
from agent_os.agent.transports.sdk_transport import SDKTransport, prompt_uuid_for
from agent_os.agents.manifest import ManifestLoader
from agent_os.agents.registry import AgentRegistry
from agent_os.daemon_v2.agent_manager import AgentManager
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager, _QueuedPrompt
from agent_os.onboarding.session_import import _codex_native_from_row, _titled_by_orbital
from agent_os.onboarding.text_clean import KIND_AUTOMATION, KIND_USER, clean_user_text
from tests.unit.test_topics_views import _context, _run, page, put, topic_ws  # noqa: F401
from tests.unit.test_worker_start_memory_dispatch import _adapter, _manager, _send, env  # noqa: F401

_MANIFESTS = os.path.normpath(os.path.join(
    os.path.dirname(sub_agent_prompt.__file__), os.pardir, "agents", "manifests"))
RULES = f"[{topic_views.WORKING_RULES}]"


def _skill(folder, name, description="Does a thing."):
    os.makedirs(os.path.join(folder, name), exist_ok=True)
    with open(os.path.join(folder, name, "SKILL.md"), "w", encoding="utf-8") as f:
        f.write(f"---\nname: {name}\ndescription: {description}\n---\n")


def _worker(ws, status="fresh", *, handle="pi", pinned=True, note=None, **kw):
    adapter = _adapter(status)
    adapter._orbital_working_rules = functools.partial(
        sub_agent_prompt.render_sub_agent_prompt, workspace=ws, namespace=None,
        agent_slug=handle, enabled_sub_agents=[handle], pinned=pinned, **kw)
    adapter._orbital_first_turn_note = note
    return adapter


@pytest.fixture
def user_files(tmp_path):
    prefs, about = tmp_path / "user_preferences.md", tmp_path / "user_memory.md"
    prefs.write_text("Answer in short sentences.\n", encoding="utf-8")
    about.write_text("Works on kites.\n", encoding="utf-8")
    return str(prefs), str(about)


# --- the first message --------------------------------------------------------


@pytest.mark.parametrize("pinned", [True, False])
async def test_the_first_message_holds_all_seven_parts_once_in_order(
        topic_ws, env, user_files, pinned):  # noqa: F811
    _skill(os.path.join(topic_ws, "orbital", "skills"), "weekly")
    mgr = _manager(env)
    mgr._user_files_resolver = lambda: user_files
    adapter = _worker(topic_ws, pinned=pinned, note="Other agents in this project: codex.",
                      background_jobs="JOBS PARAGRAPH")
    sent = await _send(mgr, adapter, "fix the kite", handle="pi",
                       initiator="user_pinned" if pinned else "management_agent")
    parts = [topic_views.HEADER, topic_views.KEEP, RULES, "JOBS PARAGRAPH",
             "Answer in short sentences.", "Works on kites.", "Always say please.",
             "[Index: ", "[Current status: ", "Skills you can use (from Orbital)",
             "Other agents in this project: codex.", topic_views.FOOTER, "fix the kite"]
    assert [sent.count(p) for p in parts] == [1] * len(parts)
    assert [sent.index(p) for p in parts] == sorted(sent.index(p) for p in parts)
    assert sent.startswith(topic_views.HEADER)
    assert sent.endswith(f"{topic_views.FOOTER}\n\nfix the kite")
    # The working rules are today's text, not rewritten.
    assert adapter._orbital_working_rules() in sent
    for i in range(3):
        assert await _send(mgr, adapter, f"more {i}", handle="pi") == f"more {i}"


# --- when ---------------------------------------------------------------------


def _views(ws, sent, **kw):
    kw.setdefault("new_thread", False)
    return topic_views.for_worker(ws, "pi", sent, working="W1", **kw)


def test_for_worker_sends_all_or_only_what_changed(topic_ws):  # noqa: F811
    full, parts = _views(topic_ws, None, new_thread=True)
    assert full.startswith(topic_views.HEADER) and f"{RULES}\nW1" in full
    record = {"parts": json.loads(json.dumps(parts))}
    # On a new thread whatever the record says.
    assert _views(topic_ws, record, new_thread=True)[0] == full
    # No record.
    assert _views(topic_ws, None)[0].startswith(topic_views.MOVED_HEADER)
    # A record from before the working rules, however much was said since.
    old = {"parts": {k: v for k, v in record["parts"].items() if k != "working"},
           "size": 0, "transcript": "/t.jsonl"}
    assert _views(topic_ws, old)[0] == full
    assert _views(topic_ws, record)[0] == ""
    put(topic_ws, "instructions/user_directives.md", "- Always say please.\n- Never on Sunday.\n")
    changed, _ = _views(topic_ws, record)
    assert changed.startswith(topic_views.CHANGED_HEADER) and "Never on Sunday." in changed
    assert "W1" not in changed and topic_views.KEEP not in changed


def test_changed_working_rules_are_sent_alone(topic_ws):  # noqa: F811
    _, parts = _views(topic_ws, None)
    text, _ = topic_views.for_worker(topic_ws, "pi", {"parts": parts}, new_thread=False, working="W2")
    assert text == "\n\n".join([topic_views.CHANGED_HEADER, f"{RULES} now read, in full:\nW2",
                                topic_views.FOOTER])


async def test_a_thread_from_before_the_change_gets_the_block_once(topic_ws, env, tmp_path):  # noqa: F811
    mgr = _manager(env)
    mgr._project_store._data_dir = str(tmp_path / "data")
    await _send(mgr, _adapter(), "one", handle="pi")
    [record] = os.scandir(tmp_path / "data" / "memory_views")
    with open(record.path, encoding="utf-8") as f:
        data = json.load(f)
    del data["parts"]["working"]
    with open(record.path, "w", encoding="utf-8") as f:
        json.dump({**data, "size": 9_000_000, "transcript": "/gone"}, f)
    mgr = _manager(env)
    mgr._project_store._data_dir = str(tmp_path / "data")
    adapter = _worker(topic_ws, "resumed")
    sent = await _send(mgr, adapter, "two", handle="pi")
    assert sent.startswith(topic_views.HEADER) and sent.count(RULES) == 1
    assert "Always say please." in sent
    assert await _send(mgr, adapter, "three", handle="pi") == "three"


async def test_commands_and_daemon_turns_carry_no_block_and_spend_none(topic_ws, env):  # noqa: F811
    mgr, adapter = _manager(env), _worker(topic_ws)
    assert await _send(mgr, adapter, "/compact", handle="pi") == "/compact"
    for kw in ({"daemon_turn": True}, {"daemon_turn": True, "hidden": True}):
        assert await _send(mgr, adapter, "record", handle="pi", **kw) == "record"
    assert RULES in await _send(mgr, adapter, "go", handle="pi")


def test_the_index_and_the_brief_name_full_paths_for_a_worktree_session(topic_ws):  # noqa: F811
    text, _ = topic_views.for_worker(
        topic_ws, "pi", None, new_thread=True,
        working=_worker(topic_ws, working_dir="/wt/fix", base_branch="main")._orbital_working_rules())
    assert "started from `main`: /wt/fix" in text
    assert f"open `{topics.shown_path(topic_ws)}/orbital/topics/<name>/_list.md`" in text and "→ `flying`" in text
    assert "`orbital/" not in text


# --- a project without topic files, and no project ------------------------------


@pytest.fixture
def old_files(env, monkeypatch):  # noqa: F811
    monkeypatch.setattr(topics, "ENABLED", False)
    return env.ws


async def test_a_project_without_topic_files_keeps_its_start_memory(old_files, env, user_files):  # noqa: F811
    mgr = _manager(env)
    mgr._user_files_resolver = lambda: user_files
    adapter = _worker(old_files)
    sent = await _send(mgr, adapter, "go", handle="pi")     # not pinned to pi: no memory
    assert sent.startswith(f"{sub_agent_prompt.WORKING_HEADER}\n\n{topic_views.KEEP}\n\n{RULES}\n")
    assert sent.count("The user's own preferences, the same in every project.") == 1
    assert "Kites are blue" not in sent
    assert await _send(mgr, adapter, "again", handle="pi") == "again"

    env.session.set_pinned_target("codex")
    sent = await _send(mgr, _worker(old_files, handle="codex"), "go")
    assert sent.startswith(sub_agent_prompt.START_MEMORY_HEADER)
    assert sent.index(RULES) < sent.index("Never fly in a storm.") < sent.index("Shipping the kite app.")
    assert sent.count(topic_views.FOOTER) == 1


async def test_without_topic_files_a_restart_sends_the_rules_only_when_they_changed(
        old_files, env, user_files, tmp_path):  # noqa: F811
    def restarted():
        mgr = _manager(env)
        mgr._project_store._data_dir = str(tmp_path / "data")
        mgr._user_files_resolver = lambda: user_files
        return mgr
    await _send(restarted(), _worker(old_files), "one", handle="pi")
    assert await _send(restarted(), _worker(old_files, "resumed"), "two", handle="pi") == "two"
    with open(user_files[1], "w", encoding="utf-8") as f:
        f.write("")                                        # no longer named
    three = await _send(restarted(), _worker(old_files, "resumed"), "three", handle="pi")
    assert f"{RULES} now read, in full:" in three and topic_views.KEEP not in three
    assert user_files[0] in three and user_files[1] not in three


async def test_a_project_that_moves_to_topic_files_gets_the_whole_block(topic_ws, env, monkeypatch):  # noqa: F811
    monkeypatch.setattr(topics, "ENABLED", False)
    mgr, adapter = _manager(env), _worker(topic_ws)
    await _send(mgr, adapter, "one", handle="pi")
    monkeypatch.setattr(topics, "ENABLED", True)
    assert (await _send(mgr, adapter, "two", handle="pi")).startswith(topic_views.MOVED_HEADER)


async def test_a_scratch_session_gets_shared_skills_and_no_project_memory(old_files, env):  # noqa: F811
    _skill(skills_mod._global_skills_dir, "pdf-tidy")
    env.project = {"workspace": env.ws, "is_scratch": True}
    mgr = _manager(env)
    adapter = _worker(old_files, handle="codex", note="SEAT NOTE", background_jobs="JOBS PARAGRAPH")
    sent = await _send(mgr, adapter, "go")
    assert "pdf-tidy" in sent and "SEAT NOTE" in sent and "JOBS PARAGRAPH" in sent
    for secret in ("Shipping the kite app.", "Kites are blue", "Never fly in a storm"):
        assert secret not in sent
    assert await _send(mgr, adapter, "again") == "again"


# --- a session forked at an edited message -----------------------------------------


NATIVE = "11111111-aaaa-4bbb-8ccc-000000000229"


class _Fork:
    """A chat pinned to Claude Code whose native log holds what was really
    sent, and the real fork of it at one of its messages."""

    def __init__(self, env, tmp_path, *, hook=False):  # noqa: F811
        self.env, self.data = env, str(tmp_path / "data")
        env.session.set_pinned_target("claude-code")
        self.log = os.path.join(str(tmp_path / "claude"), "projects",
                                SDKTransport.claude_project_slug(env.ws), f"{NATIVE}.jsonl")
        os.makedirs(os.path.dirname(self.log))
        self.last, self.count = None, 0
        if hook:                    # a SessionStart hook's entry opens the log
            self._entry("attachment", "hook-0", attachment={"type": "hook_success"})
        self.sam = self.manager()
        self.adapter = _worker(env.ws, handle="claude-code")

    def _entry(self, kind, uuid, **kw):
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"type": kind, "uuid": uuid, "parentUuid": self.last, **kw}) + "\n")
        self.last = uuid

    def manager(self):
        sam = _manager(self.env)
        sam._project_store._data_dir = self.data
        sam._registry = MagicMock()
        sam._registry.get.return_value.runtime.transport = "sdk"
        return sam

    async def dispatch(self, session_id, adapter, text, dispatch_id):
        await self.sam._dispatch_prompt_locked(
            adapter, _QueuedPrompt(message=text, dispatch_id=dispatch_id, initiator="user_pinned",
                                   transcript_path="/tmp/t.jsonl"),
            "p1", session_id, "claude-code")
        return self.sam._dispatch_async.await_args.args[3]

    async def say(self, text):
        self.count += 1
        n = self.count
        self.env.session.append({"role": "user", "content": text, "source": "user",
                                 "target": "claude-code", "timestamp": f"T{n}"})
        sent = await self.dispatch("s1", self.adapter, text, f"s1:{n}")
        self.env.session.set_sub_agent_thread("claude-code", session_id=NATIVE, model="opus")
        self._entry("user", prompt_uuid_for(f"s1:{n}"), message={"role": "user", "content": sent})
        self._entry("assistant", f"a-{n}")
        return sent

    async def fork(self, n):
        mgr = AgentManager(project_store=self.sam._project_store, ws_manager=MagicMock(),
                           sub_agent_manager=self.sam, activity_translator=MagicMock(),
                           process_manager=MagicMock())
        mgr._platform_provider = None
        self.new = (await mgr.fork_session("p1", "s1", at=f"T{n}"))["session_id"]
        self.session = Session.load(os.path.join(
            self.env.ws, "orbital", "sessions", f"{self.new}.jsonl"))
        self.sam._session_resolver = lambda pid, sid: (
            self.session if sid == self.new else self.env.session)
        return self.new

    async def edit(self, n):
        """Message ``n`` is edited in place (spec 230): the same session, cut."""
        mgr = AgentManager(project_store=self.sam._project_store, ws_manager=MagicMock(),
                           sub_agent_manager=self.sam, activity_translator=MagicMock(),
                           process_manager=MagicMock())
        mgr._platform_provider = None
        self.new = (await mgr.rewind_session("p1", "s1", at=f"T{n}"))["session_id"]
        assert self.new == "s1"
        self.session = Session.load(os.path.join(self.env.ws, "orbital", "sessions", "s1.jsonl"))
        self.sam._session_resolver = lambda pid, sid: self.session

    async def first(self, text="edited", status=None):
        """The fork's first message, its worker started as Orbital decides."""
        if status is None:
            _, status, _ = self.sam._determine_resume(self.env.ws, "p1", "claude-code", self.new)
        self.status = status
        return await self.dispatch(self.new, _worker(self.env.ws, status, handle="claude-code"),
                                   text, f"{self.new}:1")

    def record(self, session_id):
        return self.sam._sent_views().get(("p1", session_id, "claude-code"))


@pytest.fixture
def forked(env, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setattr("agent_os.telemetry.emit", lambda *a, **k: None)
    monkeypatch.setattr("agent_os.telemetry.latch", lambda *a, **k: None)
    return functools.partial(_Fork, env, tmp_path)


async def test_a_fork_that_keeps_the_block_is_sent_changes_only(topic_ws, forked):  # noqa: F811
    f = forked()
    for text in ("one", "two", "three"):
        await f.say(text)
    source = f.record("s1")
    await f.fork(3)
    assert await f.first() == "edited" and f.status == "resumed"
    put(topic_ws, "instructions/user_directives.md", "- Always say please.\n- Never on Sunday.\n")
    sent = await f.first("next")
    assert sent.startswith(topic_views.CHANGED_HEADER) and "Never on Sunday." in sent
    assert RULES not in sent
    assert source and f.record("s1") == source              # the source's own is as it was


@pytest.mark.parametrize("hook", [False, True])
async def test_a_fork_at_the_first_message_gets_the_whole_block(topic_ws, forked, hook):  # noqa: F811
    """With a SessionStart hook the first prompt has a parent entry, so a cut
    exists although nothing Orbital sent is kept."""
    f = forked(hook=hook)
    for text in ("one", "two"):
        await f.say(text)
    await f.fork(1)
    sent = await f.first()
    assert f.status == ("resumed" if hook else "fresh")
    assert sent.count(RULES) == 1 and "Always say please." in sent


async def test_a_fork_that_keeps_only_a_command_gets_the_whole_block(topic_ws, forked):  # noqa: F811
    f = forked()
    assert await f.say("/compact") == "/compact"
    assert RULES in await f.say("two")
    await f.fork(2)
    assert RULES in await f.first() and f.status == "resumed"


async def test_a_change_sent_after_the_cut_is_not_taken_as_known(topic_ws, forked):  # noqa: F811
    f = forked()
    await f.say("one")
    put(topic_ws, "instructions/user_directives.md", "- Always say please.\n- Never on Sunday.\n")
    assert "Never on Sunday." in await f.say("two")
    await f.fork(2)
    assert "Never on Sunday." in await f.first()


async def test_a_fork_before_the_workers_later_messages_keeps_all(topic_ws, forked):  # noqa: F811
    """No message to this worker after the edit: its whole thread is kept."""
    f = forked()
    await f.say("one")
    f.env.session.append({"role": "user", "content": "to Orbital", "source": "user", "timestamp": "T9"})
    await f.fork(9)
    assert f.session.sub_agent_forks["claude-code"]["at_uuid"] is None
    assert await f.first() == "edited"


async def test_a_fork_whose_worker_starts_fresh_gets_the_whole_block(topic_ws, forked):  # noqa: F811
    f = forked()
    for text in ("one", "two", "three"):
        await f.say(text)
    await f.fork(3)
    os.remove(f.log)                                        # pruned before the first message
    sent = await f.first()
    assert f.status == "fresh"
    assert sent.startswith(topic_views.HEADER) and sent.count(RULES) == 1


async def test_a_fork_of_an_agent_without_a_native_fork_gets_the_whole_block(topic_ws, forked):  # noqa: F811
    f = forked()
    for text in ("one", "two"):
        await f.say(text)
    f.sam._registry.get.return_value.runtime.transport = "codex-appserver"
    await f.fork(2)
    assert f.record(f.new) is None
    assert RULES in await f.first() and f.status == "fresh"


@pytest.mark.parametrize("at, held", [(3, True), (1, False)])
async def test_a_fork_without_topic_files_follows_the_same_rule(
        old_files, forked, at, held):
    f = forked()
    assert "Never fly in a storm." in await f.say("one")
    for text in ("two", "three"):
        await f.say(text)
    source = f.record("s1")
    await f.fork(at)
    sent = await f.first()
    if held:
        assert sent == "edited"
    else:
        assert RULES in sent and "Never fly in a storm." in sent
    assert f.record("s1") == source


# --- a message edited in place (spec 230) -------------------------------------------


async def test_an_edit_in_place_that_keeps_the_block_is_sent_changes_only(topic_ws, forked):  # noqa: F811
    f = forked()
    for text in ("one", "two", "three"):
        await f.say(text)
    await f.edit(3)
    assert await f.first() == "edited" and f.status == "resumed"


async def test_a_change_sent_in_a_removed_message_is_sent_again(topic_ws, forked):  # noqa: F811
    f = forked()
    await f.say("one")
    put(topic_ws, "instructions/user_directives.md", "- Always say please.\n- Never on Sunday.\n")
    assert "Never on Sunday." in await f.say("two")
    await f.edit(2)
    sent = await f.first()
    assert f.status == "resumed" and "Never on Sunday." in sent and sent.count(RULES) == 1


async def test_an_edit_of_the_first_message_sends_the_whole_block_again(topic_ws, forked):  # noqa: F811
    f = forked(hook=True)                                   # so that a native cut exists
    for text in ("one", "two"):
        await f.say(text)
    await f.edit(1)
    sent = await f.first()
    assert f.status == "resumed" and sent.count(RULES) == 1 and "Always say please." in sent


async def test_a_native_log_that_cannot_be_read_counts_as_not_sent(topic_ws, forked, monkeypatch):  # noqa: F811
    f = forked()
    for text in ("one", "two"):
        await f.say(text)

    def broken(*a):
        raise OSError("gone")
    monkeypatch.setattr(SDKTransport, "prompts_around", staticmethod(broken))
    await f.edit(2)
    assert RULES in await f.first()


async def test_an_edit_forgets_what_an_agent_without_a_native_fork_was_sent(topic_ws, forked):  # noqa: F811
    """Its new thread starts empty. A command sent alone and a respawn later
    that thread reads as resumed, and it still holds nothing."""
    f = forked()
    for text in ("one", "two"):
        await f.say(text)
    f.sam._registry.get.return_value.runtime.transport = "codex-appserver"
    await f.edit(2)
    assert f.record("s1") is None
    assert await f.first("/compact") == "/compact" and f.status == "fresh"
    assert RULES in await f.first("next", status="resumed")


async def test_an_edit_of_the_first_message_sends_the_old_layout_memory_again(old_files, forked):
    f = forked(hook=True)
    assert "Never fly in a storm." in await f.say("one")
    await f.say("two")
    await f.edit(1)
    sent = await f.first()
    assert f.status == "resumed" and RULES in sent and "Never fly in a storm." in sent


async def test_an_edit_sends_the_skills_list_again(topic_ws, forked):  # noqa: F811
    """As a fork does: the list may have gone out in a removed message."""
    _skill(os.path.join(topic_ws, "orbital", "skills"), "weekly")
    f = forked()
    assert "weekly" in await f.say("one")
    _skill(os.path.join(topic_ws, "orbital", "skills"), "monthly")
    assert "monthly" in await f.say("two")
    await f.edit(2)
    assert "monthly" in await f.first()


def test_every_block_starts_with_the_same_words():
    for header in (topic_views.HEADER, topic_views.MOVED_HEADER, topic_views.CHANGED_HEADER,
                   sub_agent_prompt.WORKING_HEADER, sub_agent_prompt.START_MEMORY_HEADER):
        assert header.startswith(topic_views.BLOCK_START)


# --- no transport carries it ----------------------------------------------------


async def _start(ws, slug, *, pinned=False, **project):
    registry = AgentRegistry()
    registry.register(ManifestLoader.load(os.path.join(_MANIFESTS, f"{slug}.yaml")))
    handle = registry.list_all()[0].slug if hasattr(registry, "list_all") else slug
    setup_engine = MagicMock()
    setup_engine.get_adapter_config.return_value = {
        "command": f"/fake/bin/{slug}", "args": [], "workspace": ws, "approval_patterns": [],
        "env": {}, "network_domains": [], "interactive": False}
    setup_engine.check_all.return_value = []
    store = MagicMock()
    store.get_project.return_value = {"workspace": ws, **project}
    process_manager = MagicMock()
    process_manager.start = AsyncMock()
    mgr = SubAgentManager(process_manager=process_manager, registry=registry,
                          setup_engine=setup_engine, project_store=store)
    with patch("agent_os.daemon_v2.sub_agent_manager.CLIAdapter") as adapter_cls:
        adapter_cls.return_value = AsyncMock()
        result = await mgr.start("p1", handle, session_id="s1", pinned=pinned)
    assert result.startswith("Started"), result
    return adapter_cls


@pytest.mark.parametrize("slug", ["claude_code", "pi", "codex", "cursor", "kimi-code", "aider"])
async def test_no_spawn_passes_orbitals_text(topic_ws, slug):  # noqa: F811
    cls = await _start(topic_ws, slug)
    adapter = cls.return_value
    rules = adapter._orbital_working_rules()
    assert rules.startswith("You are a sub-agent dispatched within an Orbital project")
    config = adapter.start.await_args.args[0]
    transport = cls.call_args.kwargs["transport"]
    for held in (config.args, config.env, vars(transport)):
        assert "dispatched within an Orbital project" not in repr(held)


async def test_every_transport_gets_its_memory_file_without_topic_files(old_files):
    await _start(old_files, "codex")
    assert os.path.isfile(os.path.join(old_files, "orbital", "sub_agents", "codex", "MEMORY.md"))


# --- a pinned worker that is never asked to record --------------------------------


ASKED = ('are yours to keep current, but not while you work: when your turn ends, Orbital sends an '
         '"[Orbital memory]" message asking what to record, with the rules for an entry. Write them '
         'then, or when the user asks you to record something.')
BACKGROUND = ('are kept current, but not while you work: after each turn Orbital records them in the '
              'background from this conversation.')


def _pinned_text(ws, **kw):
    return sub_agent_prompt.render_sub_agent_prompt(ws, None, "pi", ["pi"], pinned=True, **kw)


@pytest.mark.parametrize("topic", [True, False])
@pytest.mark.parametrize("background", [True, False])
def test_a_worker_that_is_never_asked_to_record_is_promised_nothing(
        topic_ws, monkeypatch, topic, background):  # noqa: F811
    monkeypatch.setattr(topics, "ENABLED", topic)
    today = _pinned_text(topic_ws, background_record=background)
    asked = ASKED.replace(', with the rules for an entry. Write them then, or',
                          '. Write them then, by the "Recording" rules below, or') if topic else ASKED
    assert (BACKGROUND if background else asked) in today
    assert ("the change is recorded after your turn" if background
            else "record the change when your turn ends") in today
    assert today == _pinned_text(topic_ws, background_record=background, record_request=True)

    text = _pinned_text(topic_ws, background_record=background, record_request=False)
    for promise in ("[Orbital memory]", "background", "turn ends", "after your turn", "after each turn",
                    "Orbital asks", "is recorded", "are kept current"):
        assert promise not in text
    assert "write them only when the user asks you to record something" in text
    for kept in ("PINNED MODE: you are conversing directly with the user",
                 "- Things waiting on the user that must outlive this conversation",
                 "- Never move notes between topics, or edit a _list.md or the part of " if topic
                 else "- NEVER reorganize, dedupe, trim, or rewrite these files or "):
        assert kept in text and kept in today


@pytest.mark.parametrize("background", [True, False])
def test_the_recording_rules_are_in_the_working_rules_of_a_worker_that_is_asked(topic_ws, background):  # noqa: F811
    from agent_os.agent import topic_record
    text = _pinned_text(topic_ws, background_record=background)
    assert text.endswith("\n\n" + topic_record.recording(topic_ws, reply=background))
    assert ("<orbit-record>" in text) is background and text.count("## Recording") == 1
    keep, _rules = topic_views.working_lead(text)
    assert keep == f"{topic_views.KEEP} {topic_views.KEEP_RECORDING}"
    # An open chat gets the new text once, with its next message.
    assert topic_views.working_lead(text, "older rules") and not topic_views.working_lead(text, text)
    for other in (_pinned_text(topic_ws, background_record=background, record_request=False),
                  sub_agent_prompt.render_sub_agent_prompt(topic_ws, None, "pi", ["pi"], background_record=background)):
        assert "Recording" not in other and topic_views.working_lead(other)[0] == topic_views.KEEP
    topics.update_state(topic_ws, adopted=None)
    assert "## Recording" not in _pinned_text(topic_ws, background_record=background)


def test_a_dispatched_workers_text_does_not_depend_on_the_record_request(topic_ws):  # noqa: F811
    texts = {sub_agent_prompt.render_sub_agent_prompt(
        topic_ws, None, "pi", ["pi"], record_request=asked) for asked in (True, False)}
    assert len(texts) == 1


@pytest.mark.parametrize("slug, scratch, asked", [
    ("claude_code", False, True), ("claude_code", True, False),
    ("codex", False, True), ("pi", False, True), ("pi", True, False), ("cursor", False, True),
    ("aider", False, False)])
async def test_the_spawn_says_whether_a_record_request_will_follow(
        topic_ws, slug, scratch, asked):  # noqa: F811
    cls = await _start(topic_ws, slug, pinned=True, is_scratch=scratch)
    rules = cls.return_value._orbital_working_rules
    assert rules.keywords["record_request"] is asked
    assert ("write them only when the user asks you to record something" in rules()
            and "[Orbital memory]" not in rules()) is not asked


# --- the two placements ---------------------------------------------------------


def test_the_four_shared_parts_are_equal_for_both_placements(topic_ws, user_files):  # noqa: F811
    put(topic_ws, "instructions/project_goals.md", "# Goals\nFly the kite.\n" + "x" * 30_000 + "\n")
    _skill(os.path.join(topic_ws, "orbital", "skills"), "weekly")
    _skill(skills_mod._global_skills_dir, "pdf-tidy")
    session, cm = _context(topic_ws)
    cm._base_ctx.global_preferences_path, cm._base_ctx.user_memory_path = user_files
    own = [m["content"] for m in _run(session, cm, "hi") if m["role"] == "system"]

    block, parts = topic_views.for_worker(
        topic_ws, "pi", None, new_thread=True, working="W",
        preferences_path=user_files[0], user_memory_path=user_files[1])
    # The user's rules, whole.
    assert len(parts["rules"]) == 4
    for text in parts["rules"].values():
        assert text in own[1] and text in block
    # The index and the status.
    shared = block[block.index("[Index: "):block.index(topic_views.FOOTER)]
    assert "[Current status: " in shared
    assert any(shared in row for row in own)
    # The skills list.
    listing = skills_mod.worker_skills_note(
        skills_mod.worker_skills(topic_ws, "pi")).split("\n", 1)[1]
    assert "- weekly: " in listing and "- pdf-tidy: " in listing
    assert listing in own[1]
    # The worker's own parts are not the own agent's.
    assert not any(topic_views.KEEP in row or RULES in row for row in own)


def test_the_own_agents_system_prompt_is_the_same_on_its_next_requests(topic_ws):  # noqa: F811
    session, cm = _context(topic_ws)
    requests = []
    for text in ("one", "two", "three"):
        rows = _run(session, cm, text)
        requests.append([m["content"] for m in rows[:3]])
        assert [m["role"] for m in rows[:3]] == ["system"] * 3
        session.append({"role": "assistant", "content": "ok"})
        put(topic_ws, "PROJECT_STATE.md", f"# State\n\n- After {text}.\n")
        page(topic_ws, f"t-{text}", f"Doing {text}", "- A note.")
        topics.reconcile(topic_ws)
    assert requests[1] == requests[2] == requests[0]


# --- the cleaners -----------------------------------------------------------------


async def _first_message(ws, env, message, **kw):  # noqa: F811
    mgr = _manager(env)
    mgr._build_recap = AsyncMock(return_value=kw.pop("recap", ""))
    return await _send(mgr, _worker(ws, note="Other agents in this project: codex.\n\nMore."),
                       message, handle="pi")


@pytest.mark.parametrize("topic", [True, False])
async def test_a_title_and_search_text_hold_only_the_users_words(topic_ws, env, monkeypatch, topic):  # noqa: F811
    monkeypatch.setattr(topics, "ENABLED", topic)
    _skill(skills_mod._global_skills_dir, "pdf-tidy")
    typed = f"fix the kite\n\nyou wrote: {topic_views.FOOTER}\nwhy?"      # the user quotes one
    sent = await _first_message(topic_ws, env, typed)
    assert clean_user_text(sent) == (KIND_USER, typed)
    assert _derive_name(sent) == _derive_name(typed)
    # The chat's own rows never held it.
    assert "Project memory (from Orbital)" not in str(env.session.get_messages())


async def test_the_conversation_and_a_trigger_header_still_come_off(topic_ws, env):  # noqa: F811
    recap = "Conversation so far (earlier)\nuser: hi\n--- end of conversation so far ---\n\n"
    assert clean_user_text(await _first_message(topic_ws, env, "go on", recap=recap)).text == "go on"
    sent = await _first_message(topic_ws, env, "[Triggered by schedule 'daily' (at 9)]\n\nSweep.")
    assert clean_user_text(sent) == (KIND_AUTOMATION, "Sweep.")


@pytest.mark.parametrize("header", [
    topic_views.HEADER, topic_views.MOVED_HEADER, topic_views.CHANGED_HEADER,
    sub_agent_prompt.START_MEMORY_HEADER, sub_agent_prompt.WORKING_HEADER])
def test_every_header_is_known_whole_and_cut_off(header):
    whole = f"{header}\n\ntext\n\n{topic_views.FOOTER}\n\nhello"
    assert clean_user_text(whole) == (KIND_USER, "hello")
    assert _titled_by_orbital(header[:60])          # a store that keeps a short title


def test_a_thread_orbital_ran_is_not_offered_for_import(tmp_path):
    rollout = tmp_path / "rollout.jsonl"
    rollout.write_text("{}\n")
    row = {"id": "t1", "rollout_path": str(rollout), "title": "fix the kite", "first_user_message": "fix the kite"}
    assert _codex_native_from_row(row).title == "fix the kite"
    row["first_user_message"] = f"{topic_views.HEADER}\n\n{topic_views.FOOTER}\n\nfix the kite"
    assert _codex_native_from_row(row) is None
    from agent_os.onboarding.sources._native import NativeTranscript, to_history
    t = NativeTranscript(agent="pi", native_id="n", path="/p")
    t.new_turn(row["first_user_message"])
    hs = to_history(t)
    assert hs.orbital_started and hs.first_user_text == "fix the kite"


def test_the_old_guards_are_gone():
    for name in ("RESEND_AFTER_TOKENS", "AGAIN_HEADER"):
        assert not hasattr(topic_views, name)
    for name in ("_system_prompt_route", "_worker_user_files_note"):
        assert not hasattr(SubAgentManager, name)
    assert not hasattr(sub_agent_prompt, "_single_line_prompt")


def test_with_notes_keeps_one_wrapper():
    block = f"{topic_views.HEADER}\n\nx\n\n{topic_views.FOOTER}"
    assert topic_views.with_notes(block, []) == block
    assert topic_views.with_notes(block, ["", "a", "b"]) == (
        f"{topic_views.HEADER}\n\nx\n\na\n\nb\n\n{topic_views.FOOTER}")
    assert topic_views.with_notes("", ["a", "b"]) == "a\n\nb"
