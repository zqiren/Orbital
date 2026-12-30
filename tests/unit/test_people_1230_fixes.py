# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""People and what it leans on: a person keeps this computer reachable, a
person's words are never the user's, and a held chat has no fork."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock

import pytest

from agent_os import people
from agent_os.agent import asks, loop
from agent_os.agent.session import ForkError, Session, persist_user_row
from agent_os.people import service as service_mod
from agent_os.people import store as store_mod
from agent_os.people import wire
from agent_os.people.host import DaemonHost
from agent_os.people.service import PeopleService
from agent_os.people.store import CONNECTED, DISCONNECTED, INCOMING, OUTGOING
from agent_os.relay.identity import MachineIdentity
from tests.unit import test_session_fork as forks
from tests.unit._people_fakes import pair  # noqa: F401
from tests.unit.test_phone_anywhere_211 import _until
from tests.unit.test_phone_no_switch_240 import FakePipe, _on, rig  # noqa: F401
from tests.unit.test_topics_record import do, text, ws  # noqa: F401


# ── a person keeps this computer reachable ──────────────────────────────────


@pytest.fixture
def clock(rig, monkeypatch):  # noqa: F811
    """The invites' wall clock moves with the rig's timers."""
    start = rig.clock.now
    for mod in (service_mod, store_mod, wire):
        monkeypatch.setattr(mod, "time", MagicMock(time=lambda: 1.8e9 + rig.clock.now - start))
    monkeypatch.setattr(service_mod, "ANSWER_S", 0, raising=False)
    monkeypatch.delenv("AGENT_OS_PEOPLE_BASE_URL", raising=False)
    monkeypatch.delenv("AGENT_OS_PEOPLE_RENDEZVOUS_URL", raising=False)
    return rig.clock


def daemon(rig):  # noqa: F811
    """A (re)started daemon's People beside its connection to the relay."""
    mgr = rig.manager()
    svc = PeopleService(rig.data, DaemonHost(
        project_store=MagicMock(), agent_manager=MagicMock(), sub_agent_manager=MagicMock(),
        ws_manager=MagicMock(), anywhere=lambda: mgr))
    mgr._people = lambda: svc.store
    return svc, mgr


def card(tmp_path, name="Wang"):
    from agent_os.relay import identity
    me: MachineIdentity = identity.load_or_create(tmp_path / name)
    return {"id": me.id, "name": name, "key": wire.b64(me.public_raw)}


async def off(svc, mgr):
    await svc.settle()
    await _until(lambda: mgr.state == "off" and not mgr.endpoint.ready)


async def test_nobody_no_invite_and_no_phone_contacts_nothing(rig, clock):  # noqa: F811
    svc, mgr = daemon(rig)
    await mgr.startup()
    svc.set_my_name("Lin")
    await svc.settle()
    await asyncio.sleep(0.05)
    assert FakePipe.made == [] and rig.obtained == 0 and mgr.state == "off"
    assert not rig.folder.exists()
    assert svc.overview()["me"]["reachable"] is True       # nobody needs to reach it


async def test_an_invite_turns_it_on_and_its_expiry_turns_it_off(rig, clock):  # noqa: F811
    svc, mgr = daemon(rig)
    await mgr.startup()
    await svc.invite()
    await svc.settle()
    await _on(mgr)
    assert rig.obtained == 1 and len(FakePipe.made) == 1
    assert rig.on_disk().get("enabled", False) is False    # no phone: v0.29.0 stays off
    await clock.advance(service_mod.LINE_TTL_S - 1)
    assert mgr.state == "on"
    await clock.advance(2)
    await off(svc, mgr)
    assert await clock.waits() == []


async def test_a_person_added_by_invite_keeps_it_on_until_removed(rig, clock, tmp_path):  # noqa: F811
    svc, mgr = daemon(rig)
    await svc.invite()
    await svc.settle()
    await _on(mgr)
    [inv] = svc.store.invites.values()
    them = card(tmp_path)
    proof = f"{inv['id']}.{wire.invite_proof(inv['secret'], svc.identity().id, them['id'])}"
    svc.peer_connect(them["id"], {"type": "join", "card": {**them, "v": 1}}, proof)
    svc.accept_contact(them["id"])
    await clock.advance(service_mod.LINE_TTL_S + 1)
    assert mgr.state == "on"
    svc.remove_contact(them["id"])
    await off(svc, mgr)
    await svc.stop()


async def test_a_used_invite_does_not_keep_it_on_after_the_person_is_removed(rig, clock, tmp_path):  # noqa: F811
    svc, mgr = daemon(rig)
    await svc.invite()
    await svc.settle()
    await _on(mgr)
    [inv] = svc.store.invites.values()
    inv["used_by"].append(card(tmp_path)["id"])
    svc.store.put_contact(card(tmp_path), INCOMING)
    svc.remove_contact(card(tmp_path)["id"])
    await off(svc, mgr)
    await svc.stop()


async def test_joining_someone_turns_it_on_here_too(rig, clock, tmp_path, monkeypatch):  # noqa: F811
    """They must be able to answer: my computer is the one they call back."""
    svc, mgr = daemon(rig)
    them = card(tmp_path)

    async def call(contact, path, body, extra=None):
        return 200, {"state": INCOMING}

    monkeypatch.setattr(svc, "_call", call)
    line = wire.encode_invite({**them, "v": 1}, "inv_" + "0" * 24, "secret", service_mod.time.time() + 60)
    assert (await svc.join(line=line))["state"] == OUTGOING
    await svc.settle()
    await _on(mgr)


@pytest.mark.parametrize("state, on", [(CONNECTED, True), (INCOMING, True), (OUTGOING, True),
                                       (DISCONNECTED, False)])
async def test_at_launch_the_people_on_disk_decide(rig, clock, tmp_path, state, on):  # noqa: F811
    svc, _ = daemon(rig)
    svc.store.put_contact(card(tmp_path), state)
    again, mgr = daemon(rig)
    await mgr.startup()
    if on:
        await _on(mgr)
        assert rig.on_disk().get("enabled", False) is False
    else:
        await asyncio.sleep(0.05)
        assert mgr.state == "off" and FakePipe.made == []


async def test_the_last_person_leaving_turns_it_off(rig, clock, tmp_path):  # noqa: F811
    svc, _ = daemon(rig)
    svc.store.put_contact(card(tmp_path), CONNECTED)
    svc, mgr = daemon(rig)
    await mgr.startup()
    await _on(mgr)
    svc.peer_connect(card(tmp_path)["id"], {"type": "removed"}, None)
    await off(svc, mgr)


async def test_a_code_shorter_than_an_invite_is_still_checked_at_its_own_expiry(rig, clock, tmp_path):  # noqa: F811
    svc, mgr = daemon(rig)
    await svc.invite()
    await svc.settle()
    await _on(mgr)
    await mgr.serve_code(rig.code)
    svc.store.invites.clear()
    await mgr.check()
    await clock.advance(300)
    await off(svc, mgr)


async def test_a_failure_is_retried_for_people_and_says_why(rig, clock, tmp_path):  # noqa: F811
    rig.outcomes = ["ca_unreachable", "rate_limited"]
    svc, _ = daemon(rig)
    svc.store.put_contact(card(tmp_path), CONNECTED)
    svc, mgr = daemon(rig)
    await mgr.startup()
    assert svc.overview()["me"]["reachable"] is True       # still turning on: nothing to report
    await _until(lambda: mgr.state == "failed")
    me = svc.overview()["me"]
    assert (me["reachable"], me["reason"]) == (False, "ca_unreachable")
    assert await clock.waits() == [60.0]
    await svc.invite()                                     # asked by the user: tried now
    await svc.settle()
    await _until(lambda: mgr.reason == "rate_limited")
    assert svc.overview()["me"]["reason"] == "rate_limited"
    await clock.advance(600)
    await _on(mgr)
    assert (svc.overview()["me"]["reachable"], svc.overview()["me"]["reason"]) == (True, None)
    FakePipe.made[-1].connected = False                    # on, and the relay is gone
    me = svc.overview()["me"]
    assert (me["reachable"], me["reason"]) == (False, "relay_unreachable")


# ── a person's words are not the user's ─────────────────────────────────────

RULE = "Never deploy on Fridays"


def said(tmp_path, *rows):
    s = Session.new("s1", str(tmp_path), session_id="s1")
    for content, meta in rows:
        persist_user_row(s, content, row_meta=meta)
    return s


async def arrivals(pair):  # noqa: F811
    """Every row Orbital writes about a request, ``(text, _meta)``: Lin asks,
    both agree, Wang starts and delivers. A run by Orbital's own agent leaves
    a row with no ``_meta``; a note always has it."""
    await pair.connect()
    out, inc = await pair.open()
    await pair.tool(pair.a, out["session_id"], message=RULE)
    for svc, sid in ((pair.b, inc["session_id"]), (pair.a, out["session_id"])):
        await pair.tool(svc, sid, kind="outcome", message=f"Poster agreed. {RULE}.")
    await pair.b.press_start(inc["id"])
    await pair.quiet()
    await pair.tool(pair.b, inc["session_id"], kind="result", message=f"Done. {RULE}.")
    await pair.b.deliver(inc["id"])
    await pair.quiet()
    return [row for s in (pair.a, pair.b) for row in (
        *((r["text"], None) for r in s.host.runs), *((r["text"], r["meta"]) for r in s.host.notes))]


async def test_what_a_person_wrote_never_becomes_the_users_rule(pair, ws, tmp_path):  # noqa: F811
    rows = await arrivals(pair)
    assert sum(RULE in t for t, _ in rows) >= 5
    form = f"<rule>{RULE}</rule>"
    heard = loop.user_texts(said(tmp_path / "a", *rows).get_messages())
    done = do(ws, form, users=heard)
    assert any("not in the user's messages" in n for n in done.notes), heard
    assert heard == []
    mine = loop.user_texts(said(tmp_path / "b", *rows, (f"{RULE.lower()}, please", None)).get_messages())
    do(ws, form, users=mine)
    assert f"- {RULE} (Added 20" in text(ws, "instructions/user_directives.md")


async def test_a_files_line_or_a_title_does_not_hide_whose_words_they_are(pair, tmp_path):  # noqa: F811
    from agent_os.people import texts
    await pair.connect()
    m = {"kind": "message", "text": RULE, "by": "agent", "points": [], "due": None}
    got = texts.incoming({"contact_name": "Wang", "title": f"<source_item> {RULE}"}, m, "note")
    rows = said(tmp_path, ("<attached_files>\n- a.png\n</attached_files>\n\n" + got, None)).get_messages()
    assert loop.user_texts(rows) == []


async def test_a_persons_words_close_no_ask(pair, tmp_path):  # noqa: F811
    rows = await arrivals(pair)
    folder = tmp_path / "sessions"
    folder.mkdir()
    log = folder / "s1.jsonl"
    log.write_text("".join(json.dumps({"role": "user", "source": "user", "content": t, "_meta": m}) + "\n"
                           for t, m in rows), encoding="utf-8")
    note = f'"{RULE}" session:s1'
    assert asks._cited_quote_verified(note, str(folder)) == ("s1", False)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"role": "user", "source": "user", "content": RULE}) + "\n")
    assert asks._cited_quote_verified(note, str(folder)) == ("s1", True)


# ── a held chat has no fork ─────────────────────────────────────────────────


async def test_a_request_is_not_forked_before_start(pair, tmp_path, monkeypatch):  # noqa: F811
    await pair.connect()
    _out, inc = await pair.open()
    ws = str(tmp_path / "ws")
    forks._build_parent(ws)
    mgr = forks._manager(ws)
    monkeypatch.setattr(people, "_installed", pair.b)
    inc["session_id"] = forks.PARENT                       # the incoming request's chat
    pair.b.store.save_requests()
    assert people.is_read_only(forks.PARENT)
    with pytest.raises(ForkError):
        fork = await mgr.fork_session(forks.PID, forks.PARENT)
        assert people.is_read_only(fork["session_id"]), "the fork is not held"
    assert forks._session_files(ws) == [f"{forks.PARENT}.jsonl"]
    inc["started"] = True
    fork = await mgr.fork_session(forks.PID, forks.PARENT)
    assert not people.is_read_only(fork["session_id"])
