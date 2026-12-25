"""Spec 226 follow-ups: a question ends when it is answered; how long an
invite lasts; the other side is told, quietly, when a person is removed."""

import asyncio
import json
import os
import time

import pytest

from agent_os import people
from agent_os.people import rules, tool, wire
from agent_os.people.service import CONNECT_PATH, PeopleError, PeopleService, ToolError
from tests.unit._people_fakes import pair  # noqa: F401
from tests.unit.test_people_226 import agree
from tests.unit.test_people_226_callers import env, send  # noqa: F401


def record_of(svc, pid, name):
    return open(os.path.join(svc.host.workspace(pid), "orbital", "people", f"{name}.md")).read()


def a_file(pair, name="banner.psd"):
    with open(os.path.join(pair.b.host.workspace("design"), name), "w") as f:
        f.write("layers")
    return name


def in_chat(svc):
    return [r for r in svc.host.runs if r["sid"] == "chat"]


# ── a question that needs no work ───────────────────────────────────────────

async def test_an_answer_ends_the_request_and_returns_to_the_first_chat(pair):
    await pair.connect()
    ra, rb = await pair.open()
    out = await pair.tool(pair.b, rb["session_id"], kind="answer", message="Yes, all three layers.")
    assert out["state"] == "answered" and "delivered" not in out
    for r in (ra, rb):
        p = rules.public(r)
        assert (p["state"], p["waiting_on"], p["actions"], p["held"]) == ("answered", [], [], False)
    assert pair.a.list_requests(waiting="me") == [] == pair.b.list_requests(open_only=True)
    assert pair.a.overview()["contacts"][0]["open"] == {"from_me": 0, "to_me": 0}
    [post] = in_chat(pair.a)
    assert "Yes, all three layers." in post["text"]
    assert "[Task source: Person · Wang · Answer]" in post["text"]
    assert post["meta"]["person_message"]["kind"] == "answer"
    note = pair.a.host.notes[-1]                       # its own chat has it, and nobody runs there
    assert note["sid"] == ra["session_id"] and "Yes, all three" in note["text"]
    for svc, pid, name in ((pair.a, "boss", "Wang"), (pair.b, "design", "Lin")):
        text = record_of(svc, pid, name)
        assert "Answer: " in text and "> Yes, all three layers." in text


async def test_nothing_more_is_sent_after_an_answer(pair):
    await pair.connect()
    ra, rb = await pair.open()
    await pair.tool(pair.b, rb["session_id"], kind="answer", message="Yes.")
    for svc, pid, r in ((pair.a, "boss", ra), (pair.b, "design", rb)):
        with pytest.raises(ToolError, match="answered.*new request"):
            svc.plan(pid, r["session_id"], {"message": "and one more?"})
    assert pair.a.plan("boss", "chat", {"to": "Wang", "message": "Another one?"}).contact


async def test_the_asker_may_go_on_until_it_is_answered(pair):
    await pair.connect()
    ra, rb = await pair.open()
    await pair.tool(pair.b, rb["session_id"], message="Which banner?")
    await pair.tool(pair.a, ra["session_id"], message="The January one.")
    with pytest.raises(ToolError, match="Only Wang's side"):
        pair.a.plan("boss", ra["session_id"], {"kind": "answer", "message": "x"})
    await pair.tool(pair.b, rb["session_id"], kind="answer", message="Yes.")
    assert ra["state"] == rb["state"] == "answered"


async def test_an_answer_with_files_waits_for_deliver(pair):
    await pair.connect()
    ra, rb = await pair.open()
    await pair.tool(pair.b, rb["session_id"], kind="answer", message="Here it is.", files=[a_file(pair)])
    assert (ra["state"], rb["state"], rb["waiting_on"]) == ("ready", "ready", ["me"])
    assert rules.actions(rb) == ["deliver", "close"] and rules.actions(ra) == ["close"]
    assert not in_chat(pair.a) and "Here it is." not in json.dumps(ra)
    await pair.b.deliver(rb["id"])
    await pair.quiet()
    assert ra["state"] == rb["state"] == "delivered"
    [post] = in_chat(pair.a)
    assert post["files"][0].endswith("banner.psd") and "agreed" not in post["text"]


async def test_an_answer_with_files_leaves_by_itself_only_with_the_switch(pair):
    await pair.connect()
    pair.b.edit_contact(pair.a.identity().id, {"switches": {"deliver_without_me": True}})
    ra, rb = await pair.open()
    await pair.tool(pair.b, rb["session_id"], kind="answer", message="Here.", files=[a_file(pair)])
    assert ra["state"] == rb["state"] == "delivered"


async def test_with_the_switch_off_the_question_is_held_first(pair):
    await pair.connect()
    pair.b.edit_contact(pair.a.identity().id, {"switches": {"answer_without_me": False}})
    ra, rb = await pair.open()
    assert pair.b.host.runs == [] and rb["waiting_on"] == ["me"]
    await pair.b.accept(rb["id"])
    await pair.quiet()
    # Both sides show the same state although the asker was told "held".
    await pair.tool(pair.b, rb["session_id"], kind="answer", message="Here.", files=[a_file(pair)])
    assert (ra["state"], rb["state"], ra["waiting_on"]) == ("ready", "ready", ["them"])
    await pair.tool(pair.b, rb["session_id"], kind="answer", message="Yes, we have it.")
    assert ra["state"] == rb["state"] == "answered"


async def test_an_answer_does_not_stand_in_for_a_commitment(pair):
    await pair.connect()
    ra, rb = await pair.open()
    await agree(pair, ra, rb)
    with pytest.raises(ToolError, match="agreed"):             # Start is Wang's to press
        pair.b.plan("design", rb["session_id"], {"kind": "answer", "message": "x"})
    await pair.b.press_start(rb["id"])
    with pytest.raises(ToolError, match="`result`"):
        pair.b.plan("design", rb["session_id"], {"kind": "answer", "message": "x"})
    ra, rb = await pair.open()
    await pair.tool(pair.b, rb["session_id"], kind="stuck", message="Money.",
                    points=[{"who": "me", "text": "Pay?"}])
    with pytest.raises(ToolError, match="waits for Wang"):
        pair.b.plan("design", rb["session_id"], {"kind": "answer", "message": "We pay."})


async def test_an_answer_leaves_no_open_proposal_behind(pair):
    await pair.connect()
    ra, rb = await pair.open()
    await pair.tool(pair.b, rb["session_id"], kind="outcome", message="Wang redraws it by Friday.")
    await pair.tool(pair.a, ra["session_id"], message="No need, only tell me if it exists.")
    await pair.tool(pair.b, rb["session_id"], kind="answer", message="It exists.")
    assert ra["outcome_md"] is None and rb["outcome_md"] is None


async def test_work_agreed_after_a_drafted_answer_still_needs_start(pair):
    await pair.connect()
    ra, rb = await pair.open()
    await pair.tool(pair.b, rb["session_id"], kind="answer", message="Here.", files=[a_file(pair)])
    pair.a.person_wrote(ra["session_id"])
    await agree(pair, ra, rb)
    assert ra["state"] == rb["state"] == "agreed" and "start" in rules.actions(rb)


async def test_an_answer_is_allowed_at_the_ceiling(pair):
    await pair.connect()
    ra, rb = await pair.open()
    for i in range(5):
        await pair.tool(pair.b, rb["session_id"], message=f"q{i}")
        await pair.tool(pair.a, ra["session_id"], message=f"a{i}")
    await pair.tool(pair.b, rb["session_id"], kind="answer", message="Yes.")
    assert ra["state"] == "answered"


async def test_only_the_asked_side_can_answer(pair):
    await pair.connect()
    ra, rb = await pair.open()
    body = {"v": 1, "id": "msg_" + "a" * 24, "request": rb["id"], "kind": "answer", "text": "x"}
    with pytest.raises(PeopleError, match="invalid"):
        await pair.b.peer_message(pair.a.identity().id, body)
    assert rb["state"] == "sent"


def test_the_tool_says_it_and_stays_short():
    assert "answer" in tool.PARAMETERS["properties"]["kind"]["enum"]
    text = json.dumps({"d": tool.DESCRIPTION, "p": tool.PARAMETERS})
    assert len(text) < 2600


# ── how long an invite lasts ────────────────────────────────────────────────

def seconds_left(iso, now):
    from datetime import datetime
    return round(datetime.fromisoformat(iso).timestamp() - now)


async def test_the_line_lasts_a_day_and_the_code_ten_minutes(pair, monkeypatch):
    now = time.time()
    monkeypatch.setattr(wire.time, "time", lambda: now)
    ttls = []
    real = pair.a.host.rendezvous_put

    async def put(name, blob, ttl):
        ttls.append(ttl)
        return await real(name, blob, ttl)
    pair.a.host.rendezvous_put = put
    inv = await pair.a.invite()
    assert (seconds_left(inv["expires_at"], now), seconds_left(inv["code_expires_at"], now)) == (86_400, 600)
    team = await pair.a.invite(team=True)
    assert (seconds_left(team["expires_at"], now), seconds_left(team["code_expires_at"], now)) == (7 * 86_400, 600)
    assert ttls == [600, 600]
    monkeypatch.setattr(wire.time, "time", lambda: now + 601)
    with pytest.raises(PeopleError, match="expired"):
        await pair.b.join(code=inv["code"])                 # even if whoever stores it kept it
    pair.a.store.save_contacts()                            # the sweep of old invites
    assert (await pair.b.join(line=inv["line"]))["state"] == "outgoing"


async def test_the_codes_own_secret_dies_with_it(pair, monkeypatch):
    inv = await pair.a.invite()
    [(_, blob)] = pair.net.codes.items()
    behind = wire.decode_invite(wire.open_invite(inv["code"], blob))
    line = wire.decode_invite(inv["line"])
    assert behind["id"] == line["id"] and behind["secret"] != line["secret"]
    me, joiner = pair.a.identity().id, "x" * 20
    def works(secret):
        return pair.a._invite_for(f"{line['id']}.{wire.invite_proof(secret, me, joiner)}", joiner) is not None
    assert works(behind["secret"]) and works(line["secret"])
    now = time.time()
    monkeypatch.setattr(wire.time, "time", lambda: now + 601)
    assert not works(behind["secret"]) and works(line["secret"])
    monkeypatch.setattr(wire.time, "time", lambda: now + 86_401)
    assert not works(line["secret"])


async def test_code_and_line_are_one_invite_for_one_person(pair):
    inv = await pair.a.invite()
    await pair.b.join(code=inv["code"])
    third = pair.make("Zhao", ["z"])
    with pytest.raises(PeopleError, match="invalid"):
        await third.join(line=inv["line"])
    await third.stop()


async def test_no_code_no_code_expiry(pair):
    async def none(*_a):
        return False
    pair.a.host.rendezvous_put = none
    inv = await pair.a.invite()
    assert inv["code"] is None and inv["code_expires_at"] is None


# ── removed ─────────────────────────────────────────────────────────────────

async def test_removing_tells_the_other_side_quietly(pair):
    await pair.connect()
    ra, rb = await pair.open()
    await pair.tool(pair.b, rb["session_id"], message="Which size?")
    runs, notes, marks = len(pair.b.host.runs), len(pair.b.host.notes), len(pair.b.host.marks)
    pair.b.host.events.clear()
    a, b = pair.a.identity().id, pair.b.identity().id
    pair.a.remove_contact(b)
    await pair.quiet()
    assert b not in pair.a.store.contacts and pair.a.outbox._files() == []
    [c] = pair.b.overview()["contacts"]
    assert (c["id"], c["state"], c["open"]) == (a, "disconnected", {"from_me": 0, "to_me": 0})
    assert ra["state"] == rb["state"] == "closed" and rb["waiting_on"] == []
    assert pair.b.list_requests(waiting="me") == [] and not pair.b.store.any_connected()
    assert (len(pair.b.host.runs), len(pair.b.host.notes), len(pair.b.host.marks)) == (runs, notes, marks)
    assert {e["type"] for e in pair.b.host.events} == {"people.changed"}
    assert "Which size?" in record_of(pair.b, "design", "Lin")
    assert "Which size?" in record_of(pair.a, "boss", "Wang")


async def test_the_removal_waits_for_a_computer_that_is_off(pair):
    await pair.connect()
    _, rb = await pair.open()
    a, b = pair.a.identity().id, pair.b.identity().id
    pair.net.down.add("http://wang")
    pair.a.remove_contact(b)
    await pair.a.stop()
    assert len(pair.a.outbox._files(b)) == 1 and rb["state"] == "sent"
    pair.net.down.clear()
    again = PeopleService(pair.a.store.data_dir, pair.a.host)     # restarted meanwhile
    await again.start()
    pair.a = again
    await pair.quiet()
    assert pair.b.store.contacts[a]["state"] == "disconnected" and rb["state"] == "closed"
    assert again.outbox._files() == []


async def test_nothing_waits_to_be_sent_to_someone_who_removed_me(pair, monkeypatch):
    from agent_os.people import service
    await pair.connect()
    _, rb = await pair.open()
    monkeypatch.setattr(service, "SEND_WAIT_S", 0.05)
    pair.net.down.add("http://lin")
    out = await pair.b.execute(pair.b.plan("design", rb["session_id"], {"message": "Which size?"}),
                               "design", rb["session_id"])
    assert out["delivered"] is False and len(pair.b.outbox._files()) == 1
    pair.a.remove_contact(pair.b.identity().id)
    await pair.a.settle()
    while pair.b.store.any_connected():
        await asyncio.sleep(0.01)
    assert pair.b.outbox._files() == []
    assert rb["state"] == "closed"


async def test_the_tool_says_not_connected_at_once(pair, monkeypatch):
    await pair.connect()
    _, rb = await pair.open()
    third = pair.make("Zhao", ["z"])
    await third.join(line=(await pair.b.invite())["line"])
    pair.b.accept_contact(third.identity().id)
    pair.a.remove_contact(pair.b.identity().id)
    await pair.quiet()
    monkeypatch.setattr(people, "_installed", pair.b)
    asked = []

    async def approve(card):
        asked.append(card)
        return True
    for args in ({"to": "Lin", "message": "hi"}, {"request": rb["id"], "message": "hi"}):
        text = await tool.run("design", "other-chat", args, approve=approve)
        assert text.startswith("Error: Lin is not connected") and asked == []
    await third.stop()


async def test_the_removed_side_is_a_stranger_from_then_on(pair):
    await pair.connect()
    await pair.open()
    a, b = pair.a.identity().id, pair.b.identity().id
    contact = dict(pair.b.store.contacts[a])
    pair.a.remove_contact(b)
    await pair.quiet()
    status, _ = await pair.b._call(contact, "/api/v2/peer/messages", {"kind": "message"})
    assert status == 401
    status, _ = await pair.b._call(contact, CONNECT_PATH, {"type": "accepted"})
    assert status == 401


async def test_a_disconnected_person_can_only_be_removed(pair):
    await pair.connect()
    a, b = pair.a.identity().id, pair.b.identity().id
    pair.a.remove_contact(b)
    await pair.quiet()
    with pytest.raises(PeopleError, match="not_now"):
        pair.b.accept_contact(a)
    pair.b.remove_contact(a)
    assert pair.b.outbox._files() == [] and pair.b.store.contacts == {}


@pytest.mark.parametrize("inviter", ["the one who removed", "the one who was removed"])
async def test_a_new_invite_connects_them_again(pair, inviter):
    await pair.connect()
    a, b = pair.a.identity().id, pair.b.identity().id
    pair.a.remove_contact(b)
    await pair.quiet()
    first, second = (pair.a, pair.b) if inviter == "the one who removed" else (pair.b, pair.a)
    await second.join(line=(await first.invite())["line"])
    assert first.store.contacts[second.identity().id]["state"] == "incoming"
    assert not first.store.any_connected() and not second.store.any_connected()
    first.accept_contact(second.identity().id)
    await pair.quiet()
    assert pair.a.store.contacts[b]["state"] == pair.b.store.contacts[a]["state"] == "connected"
    assert pair.b.store.contacts[a]["projects"] == ["design"]         # what Wang had set
    ra, rb = await pair.open()
    assert rb["state"] == "sent" and len(pair.b.store.contacts) == 1


async def test_an_undelivered_removal_does_not_undo_a_new_connection(pair):
    await pair.connect()
    a, b = pair.a.identity().id, pair.b.identity().id
    pair.net.down.add("http://wang")
    pair.a.remove_contact(b)
    await pair.a.stop()                                      # the farewell is still on disk
    pair.a.outbox._stopped = False
    pair.net.down.clear()
    await pair.b.join(line=(await pair.a.invite())["line"])
    pair.a.accept_contact(b)
    await pair.quiet()
    assert pair.b.store.contacts[a]["state"] == "connected" == pair.a.store.contacts[b]["state"]


async def test_a_withdrawn_request_to_connect_goes_away(pair):
    await pair.b.join(line=(await pair.a.invite())["line"])
    pair.b.remove_contact(pair.a.identity().id)
    await pair.quiet()
    assert pair.a.store.contacts == {}


def test_the_removal_is_signed_and_counts_once(env):  # noqa: F811
    svc, client, peer = env
    raw = json.dumps({"type": "removed"}).encode()
    from agent_os.relay.identity import MachineIdentity
    stranger = MachineIdentity.from_seed(b"\7" * 32)
    assert send(client, svc, stranger, {"type": "removed"}, path=CONNECT_PATH).status_code == 401
    assert client.post(CONNECT_PATH, content=raw).status_code == 403
    headers = wire.sign_headers(peer, svc.identity().id, "POST", CONNECT_PATH, raw)
    assert client.post(CONNECT_PATH, content=raw, headers=headers).json() == {"state": "disconnected"}
    assert send(client, svc, peer).status_code == 401
    svc.store.contacts[peer.id]["state"] = "connected"        # connected again; the old bytes return
    assert client.post(CONNECT_PATH, content=raw, headers=headers).json() == {"state": "connected"}
