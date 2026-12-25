"""Spec 226: contacts, the request's rules, the tool's rules, the lock."""

import json
import os

import pytest

from agent_os import people
from agent_os.people import rules, tool, wire
from agent_os.people.service import MESSAGES_PATH, PeopleError, ToolError
from tests.unit._people_fakes import pair  # noqa: F401


def both(pair, rid):
    return pair.a.store.requests[rid], pair.b.store.requests[rid]


# ── connecting ──────────────────────────────────────────────────────────────

async def test_code_connects_both_after_accept(pair):
    inv = await pair.a.invite()
    assert len(inv["code"]) == 9 and inv["line"].startswith("orbital-invite:")
    assert inv["line"][20:60] not in json.dumps(pair.net.codes)      # sealed
    joined = await pair.b.join(code=inv["code"].lower().replace("-", " "))
    assert joined["name"] == "Lin" and joined["state"] == "outgoing"
    [c] = pair.a.overview()["contacts"]
    assert (c["name"], c["state"], c["projects"]) == ("Wang", "incoming", [])
    assert not pair.a.store.any_connected() and not pair.b.store.any_connected()
    pair.a.accept_contact(c["id"])
    await pair.quiet()
    assert pair.a.store.any_connected() and pair.b.store.any_connected()
    assert {"type": "people.changed"} in pair.b.host.events


async def test_pasted_line_and_single_use(pair):
    inv = await pair.a.invite()
    await pair.b.join(line=f"join me: {inv['line']} \n")
    third = pair.make("Zhao", ["z"])
    with pytest.raises(PeopleError, match="invalid"):
        await third.join(line=inv["line"])
    team = await pair.a.invite(team=True)
    await third.join(line=team["line"])
    fourth = pair.make("Sun", ["s"])
    await fourth.join(line=team["line"])
    assert {c["name"] for c in pair.a.store.contacts.values()} == {"Wang", "Zhao", "Sun"}
    for s in (third, fourth):
        await s.stop()


async def test_wrong_expired_and_unreachable(pair, monkeypatch):
    for code in ("ABCD-EFGH", "nonsense", ""):
        with pytest.raises(PeopleError, match="invalid"):
            await pair.b.join(code=code)
    inv = await pair.a.invite()
    pair.net.down.add("http://lin")
    with pytest.raises(PeopleError, match="unreachable"):
        await pair.b.join(line=inv["line"])
    pair.net.down.clear()
    now = wire.time.time()
    monkeypatch.setattr(wire.time, "time", lambda: now + 86_401)
    with pytest.raises(PeopleError, match="expired"):
        await pair.b.join(line=inv["line"])
    assert pair.a.overview()["contacts"] == [] == pair.b.overview()["contacts"]


def test_card_url_is_ignored_without_the_dev_override(monkeypatch):
    monkeypatch.setenv("AGENT_OS_PEOPLE_BASE_URL", "http://evil")
    card = wire.make_card("X", b"k" * 32)
    assert wire.read_card(card)["url"] == "http://evil"
    monkeypatch.delenv("AGENT_OS_PEOPLE_BASE_URL")
    assert wire.read_card(card)["url"] is None


async def test_remove_closes_and_stops_delivery(pair):
    await pair.connect()
    ra, rb = await pair.open()
    pair.a.remove_contact(pair.b.identity().id)
    assert ra["state"] == "closed" and not pair.a.store.any_connected()
    n = len(pair.a.host.runs)
    await pair.b.execute(pair.b.plan("design", rb["session_id"], {"message": "hello?"}),
                         "design", rb["session_id"])
    assert len(pair.a.host.runs) == n


# ── the exchange ────────────────────────────────────────────────────────────

async def test_new_request_on_both_sides(pair):
    await pair.connect()
    ra, rb = await pair.open()
    assert (ra["direction"], rb["direction"]) == ("out", "in")
    assert ra["origin_session_id"] == "chat" and rb["project_id"] == "design"
    seed = pair.a.host.notes[0]
    assert seed["sid"] == ra["session_id"] and "launch is Wednesday" in seed["text"]
    assert seed["meta"]["person_request_seed"]["notes"] == "The launch is Wednesday."
    assert [m["meta"]["request_id"] for m in pair.a.host.marks if m["sid"] == "chat"] == [ra["id"]]
    assert pair.b.host.names == {rb["session_id"]: "Lin: January poster"}
    run = pair.b.host.runs[0]
    assert run["sid"] == rb["session_id"]
    assert run["text"].startswith("Lin: January poster\n")
    assert "[Task source: Person · Lin · New request]" in run["text"]
    assert "launch is Wednesday" not in json.dumps(rb)       # notes never leave
    assert pair.b.mark_for_session(rb["session_id"]) == {
        "request_id": rb["id"], "contact_id": pair.a.identity().id, "contact_name": "Lin"}


async def test_alignment_same_outcome_agrees_and_start_unlocks(pair):
    await pair.connect()
    ra, rb = await pair.open()
    assert pair.b.is_read_only(rb["session_id"]) and pair.a.is_read_only(ra["session_id"])
    await pair.tool(pair.b, rb["session_id"], message="Which size?")
    assert (ra["state"], rb["state"], ra["exchanges"]) == ("aligning", "aligning", 1)
    assert pair.a.host.runs[-1]["sid"] == ra["session_id"]
    await pair.tool(pair.a, ra["session_id"], message="A2")
    await pair.tool(pair.b, rb["session_id"], kind="outcome", message="Wang drafts it by Tuesday.",
                    due="2026-01-06T18:00+08:00")
    assert ra["outcome_md"] == "Wang drafts it by Tuesday." and ra["state"] == "aligning"
    runs = len(pair.b.host.runs)
    out = await pair.tool(pair.a, ra["session_id"], kind="outcome", message="Wang drafts it  by Tuesday.")
    assert "Both sides agree" in out["next"]
    assert (ra["state"], ra["waiting_on"]) == ("agreed", ["them"])
    assert (rb["state"], rb["waiting_on"]) == ("agreed", ["me"])
    assert ra["due"] == rb["due"] and len(pair.b.host.runs) == runs      # nobody runs to say ok
    post = pair.a.host.runs[-1]
    assert post["sid"] == "chat" and "Wang drafts it" in post["text"]
    with pytest.raises(ToolError, match="agreed"):
        pair.a.plan("boss", ra["session_id"], {"message": "thanks!"})
    with pytest.raises(PeopleError):
        await pair.a.press_start(ra["id"])                      # the recipient's only
    await pair.b.press_start(rb["id"])
    await pair.quiet()
    assert ra["state"] == rb["state"] == "in_progress"
    assert not pair.b.is_read_only(rb["session_id"]) and pair.a.is_read_only(ra["session_id"])
    assert "pressed Start" in pair.b.host.runs[-1]["text"]


async def agree(pair, ra, rb, *, a_asks=False, b_asks=False, text="Wang delivers on Monday."):
    await pair.tool(pair.b, rb["session_id"], kind="outcome", message=text, ask_my_person=b_asks)
    await pair.tool(pair.a, ra["session_id"], kind="outcome", message=text, ask_my_person=a_asks)


async def test_changed_outcome_waits_for_the_sender(pair):
    await pair.connect()
    ra, rb = await pair.open()
    await agree(pair, ra, rb, a_asks=True, b_asks=True)
    assert (ra["state"], ra["waiting_on"]) == ("waiting", ["me"])
    assert (rb["state"], rb["waiting_on"]) == ("waiting", ["them"])   # Start is Wang's one decision
    assert not [r for r in pair.a.host.runs if r["sid"] == "chat"]
    assert (rules.actions(ra), rules.actions(rb)) == (["accept", "decline", "close"], ["decline", "close"])
    with pytest.raises(PeopleError):
        await pair.b.press_start(rb["id"])
    await pair.a.accept(ra["id"])
    await pair.quiet()
    assert (ra["state"], rb["state"], rb["waiting_on"]) == ("agreed", "agreed", ["me"])
    assert pair.a.host.runs[-1]["sid"] == "chat"


async def test_result_waits_for_deliver_then_returns_with_file(pair):
    await pair.connect()
    ra, rb = await pair.open()
    with pytest.raises(ToolError, match="not pressed Start"):
        pair.b.plan("design", rb["session_id"], {"kind": "result", "message": "done"})
    await agree(pair, ra, rb)
    await pair.b.press_start(rb["id"])
    f = os.path.join(pair.b.host.workspace("design"), "poster.txt")
    open(f, "w").write("draft")
    with pytest.raises(ToolError, match="leave only with kind `result`"):
        pair.b.plan("design", rb["session_id"], {"message": "a preview", "files": ["poster.txt"]})
    await pair.tool(pair.b, rb["session_id"], kind="result", message="Done.", files=["poster.txt"])
    assert (ra["state"], rb["state"], rb["waiting_on"]) == ("ready", "ready", ["me"])
    assert rules.actions(rb) == ["deliver", "close"] and rules.actions(ra) == ["close"]
    assert ra["messages"][-1]["kind"] != "result"               # nothing left yet
    open(f, "w").write("edited by Wang")
    await pair.b.deliver(rb["id"])
    await pair.quiet()
    assert ra["state"] == rb["state"] == "delivered"
    post = pair.a.host.runs[-1]
    assert post["sid"] == "chat"
    got = os.path.join(pair.a.host.workspace("boss"), post["files"][0])
    assert open(got).read() == "edited by Wang" and post["files"][0].startswith("orbital/people/files/")
    for svc, pid, name in ((pair.a, "boss", "Wang"), (pair.b, "design", "Lin")):
        text = open(os.path.join(svc.host.workspace(pid), "orbital", "people", f"{name}.md")).read()
        assert "> Please draft the poster" in text
        assert "## " in text and "Agreed outcome" in text and "Delivered result" in text


async def test_ceiling_allows_only_agreement_or_stuck(pair):
    await pair.connect()
    ra, rb = await pair.open()
    for i in range(5):
        await pair.tool(pair.b, rb["session_id"], message=f"q{i}")
        await pair.tool(pair.a, ra["session_id"], message=f"a{i}")
    assert ra["exchanges"] == rb["exchanges"] == 10
    for kind in ("message", "outcome"):
        with pytest.raises(ToolError, match="stuck"):
            pair.b.plan("design", rb["session_id"], {"message": "again", "kind": kind})
    await pair.tool(pair.b, rb["session_id"], kind="stuck", message="Open.",
                    points=[{"who": "them", "text": "Pay for photos?"}])
    assert (rb["state"], rb["waiting_on"]) == ("waiting", ["them"])
    assert ra["waiting_on"] == ["me"] and ra["points"] == [{"who": "me", "text": "Pay for photos?"}]


async def test_stuck_point_is_the_persons(pair):
    await pair.connect()
    ra, rb = await pair.open()
    runs = len(pair.a.host.runs)
    await pair.tool(pair.b, rb["session_id"], kind="stuck", message="Money.",
                    points=[{"who": "them", "text": "Pay for photos?"}])
    assert len(pair.a.host.runs) == runs                       # no agent answers it
    with pytest.raises(ToolError, match="waits for Lin"):
        pair.a.plan("boss", ra["session_id"], {"message": "Yes, buy them."})
    pair.a.person_wrote(ra["session_id"])
    await pair.tool(pair.a, ra["session_id"], message="Lin agrees to buy them.")
    assert ra["state"] == rb["state"] == "aligning" and rb["points"] == []
    assert "Lin agrees" in pair.b.host.runs[-1]["text"]


async def test_a_change_of_mind_reopens_both_sides(pair):
    await pair.connect()
    ra, rb = await pair.open()
    await agree(pair, ra, rb)
    pair.a.person_wrote(ra["session_id"])
    await pair.tool(pair.a, ra["session_id"], message="Lin needs it on Friday after all.")
    assert ra["state"] == rb["state"] == "aligning"
    assert "Friday after all" in pair.b.host.runs[-1]["text"]


async def test_answer_switch_off_holds(pair):
    await pair.connect()
    pair.b.edit_contact(pair.a.identity().id, {"switches": {"answer_without_me": False}})
    ra, rb = await pair.open()
    assert pair.b.host.runs == [] and len(pair.b.host.notes) == 1
    assert (rb["state"], rb["waiting_on"], ra["waiting_on"]) == ("waiting", ["me"], ["them"])
    await pair.b.accept(rb["id"])
    await pair.quiet()
    assert len(pair.b.host.runs) == 1 and rb["waiting_on"] == []


async def test_an_agent_that_stops_without_answering_waits_for_its_person(pair, monkeypatch):
    import asyncio
    from agent_os.people import service
    monkeypatch.setattr(service, "WATCH_S", 0.01)
    pair.b.host.at_work = True
    await pair.connect()
    ra, rb = await pair.open()
    await asyncio.sleep(0.1)
    assert rb["waiting_on"] == []                              # still at work
    pair.b.host.at_work = False                                # its turn ended: a usage limit
    await asyncio.sleep(0.1)
    await pair.quiet()
    assert (rb["state"], rb["waiting_on"], ra["waiting_on"]) == ("waiting", ["me"], ["them"])
    pair.b.host.at_work = True
    await pair.b.accept(rb["id"])
    await pair.quiet()
    assert "Go on" in pair.b.host.runs[-1]["text"]
    await pair.tool(pair.b, rb["session_id"], message="Which size?")
    assert rb["state"] == "aligning" and ra["waiting_on"] in ([], ["me"])


async def test_trusted_switches_start_and_deliver(pair):
    await pair.connect()
    pair.b.edit_contact(pair.a.identity().id,
                        {"switches": {"start_without_me": True, "deliver_without_me": True}})
    ra, rb = await pair.open()
    await agree(pair, ra, rb)
    assert ra["state"] == rb["state"] == "in_progress"
    await pair.tool(pair.b, rb["session_id"], kind="result", message="Done.")
    assert ra["state"] == rb["state"] == "delivered"


# ── where it lands ──────────────────────────────────────────────────────────

async def test_no_allowed_project_runs_nothing_until_placed(pair):
    await pair.connect(projects=())
    ra, rb = await pair.open()
    assert rb["project_id"] is None and rb["waiting_on"] == ["me"]
    assert pair.b.host.runs == [] == pair.b.host.notes
    assert rules.public(rb)["actions"] == ["place", "decline", "close"]
    await pair.b.place(rb["id"], "other")
    await pair.quiet()
    assert rb["project_id"] == "other" and len(pair.b.host.runs) == 1


async def test_several_projects_use_the_picker_within_the_list(pair):
    await pair.connect(projects=("design", "other"))
    pair.b.host.pick = "not-allowed"
    _, rb = await pair.open()
    assert rb["project_id"] is None
    pair.b.host.pick = "other"
    _, rb = await pair.open()
    assert rb["project_id"] == "other"
    pair.b.edit_contact(pair.a.identity().id, {"fixed_project": "design"})
    _, rb = await pair.open()
    assert rb["project_id"] == "design"


# ── delivery ────────────────────────────────────────────────────────────────

async def test_offline_waits_and_arrives_once(pair, monkeypatch):
    from agent_os.people import service
    await pair.connect()
    monkeypatch.setattr(service, "SEND_WAIT_S", 0.05)
    pair.net.down.add("http://wang")
    out = await pair.a.execute(pair.a.plan("boss", "chat", {"to": "Wang", "message": "hi"}), "boss", "chat")
    assert out["delivered"] is False and "not reachable" in out["note"]
    assert len(os.listdir(pair.a.outbox.folder)) == 1
    body = json.load(open(os.path.join(pair.a.outbox.folder, os.listdir(pair.a.outbox.folder)[0])))["body"]
    pair.net.down.clear()
    pair.a.outbox.kick(pair.b.identity().id)
    await pair.quiet()
    assert len(pair.b.host.runs) == 1 and os.listdir(pair.a.outbox.folder) == []
    again = await pair.b.peer_message(pair.a.identity().id, body)
    assert again == {"status": "duplicate"} and len(pair.b.host.runs) == 1


async def test_restart_picks_up_what_was_not_handed_on(pair):
    from agent_os.people.service import PeopleService
    await pair.connect()
    _, rb = await pair.open()
    rb["pending"] = [rb["messages"][0]["id"]]
    pair.b.store.save_requests()
    runs = len(pair.b.host.runs)
    again = PeopleService(pair.b.store.data_dir, pair.b.host)
    await again.start()
    await again.settle()
    assert len(pair.b.host.runs) == runs + 1
    await again.stop()


# ── the tool ────────────────────────────────────────────────────────────────

async def test_tool_rules_for_a_new_request(pair):
    await pair.connect()
    with pytest.raises(ToolError, match="Wang"):
        pair.a.plan("boss", "chat", {"to": "Wan", "message": "x"})
    outside = pair.tmp / "secret.txt"
    outside.write_text("s")
    os.symlink(outside, os.path.join(pair.a.host.workspace("boss"), "link.txt"))
    for bad in ("../secret.txt", str(outside), "link.txt", "missing.txt"):
        with pytest.raises(ToolError, match="not a file in this project"):
            pair.a.plan("boss", "chat", {"to": "Wang", "message": "x", "files": [bad]})
    p = pair.a.plan("boss", "chat", {"to": "wang", "message": "x", "notes_for_my_side": "private"})
    assert p.needs_approval and "private" not in json.dumps(p.card())
    pair.a.edit_contact(pair.b.identity().id, {"switches": {"send_without_confirm": True}})
    assert not pair.a.plan("boss", "chat", {"to": "Wang", "message": "x"}).needs_approval


async def test_a_request_chat_cannot_reach_anyone_else(pair):
    await pair.connect()
    ra, rb = await pair.open()
    ra2, rb2 = await pair.open()
    for args in ({"to": "Somebody", "message": "x"}, {"request": rb2["id"], "message": "x"}):
        with pytest.raises(ToolError, match="only send to the request"):
            pair.b.plan("design", rb["session_id"], args)
    assert pair.b.plan("design", rb["session_id"], {"to": "Lin", "message": "x"}).request is rb


async def test_declined_card_sends_nothing(pair, monkeypatch):
    await pair.connect()
    monkeypatch.setattr(people, "_installed", pair.a)
    cards = []

    async def no(card):
        cards.append(card)
        return False
    text = await tool.run("boss", "chat", {"to": "Wang", "message": "x"}, approve=no)
    assert text.startswith("Error: not sent") and cards[0]["to"] == "Wang"
    assert pair.a.store.requests == {}


async def test_tool_and_lock_follow_the_contacts(pair, monkeypatch):
    monkeypatch.setattr(people, "_installed", pair.b)
    assert not people.connected()
    await pair.connect()
    assert people.connected()
    _, rb = await pair.open()
    guard = tool.read_only_guard(rb["session_id"])
    for name in ("write", "edit", "shell", "agent_message", "trigger", "browser", "some_connector__send"):
        assert guard({"name": name}) == tool.READ_ONLY_TEXT
    for name in ("read", "grep", tool.NAME):
        assert guard({"name": name}) is None
    rb["started"] = True
    assert guard({"name": "write"}) is None
    assert tool.read_only_guard("ordinary")({"name": "write"}) is None


@pytest.mark.parametrize("preset", ["hands_off", "check_in", "supervised"])
async def test_confirmation_under_every_preset(pair, monkeypatch, preset):
    from agent_os.agent.prompt_builder import Autonomy
    from agent_os.daemon_v2.autonomy import AutonomyInterceptor
    await pair.connect()
    monkeypatch.setattr(people, "_installed", pair.a)
    ra, _ = await pair.open()
    i = AutonomyInterceptor(Autonomy(preset), None, "boss", session_id="chat")
    i.activate_bypass_all()
    call = {"name": tool.NAME, "arguments": {"to": "Wang", "message": "x"}}
    i.record_approval(tool.NAME, call["arguments"])
    assert i.should_intercept(call)
    assert not i.should_intercept({"name": tool.NAME, "arguments": {"request": ra["id"], "message": "x"}})


# ── due ─────────────────────────────────────────────────────────────────────

def test_due_flags_are_computed_when_read():
    from datetime import datetime, timedelta, timezone
    r = rules.new_request("req_1", {"id": "x", "name": "X"}, "in", "t", "now")
    now = datetime(2026, 1, 6, 12, tzinfo=timezone.utc)
    for hours, want in ((4, (False, False)), (2, (True, False)), (-1, (False, True))):
        r["due"] = (now + timedelta(hours=hours)).isoformat()
        assert rules.due_flags(r, now) == want
    r["state"] = "delivered"
    assert rules.due_flags(r, now) == (False, False)
    assert rules.parse_due("2026-01-06")[11:16] == "23:59"
