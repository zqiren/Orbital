# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""One message that answers several asks (2026-12-25).

The composer's card lists every open ask and sends the filled answers as one
message. The daemon closes exactly those asks, each in the user's own words,
and still accepts the single ``ask_id`` / ``ask_answer`` an older client sends.
"""

from __future__ import annotations

import pytest

from agent_os.agent import asks
from agent_os.agent.session import _derive_name
from tests.unit.test_import_scan_160 import _confirm_env


def _wire(pairs):
    return "\n\n".join(
        f'[Answer to ask {i}, already closed: "{q}"]\n{a}' for i, q, a in pairs)


def _env(tmp_path, monkeypatch, **kw):
    tc, deps, pid, sid, ws, scan_id, _ = _confirm_env(tmp_path, keyed=True, **kw)
    sent = []

    async def spy(project_id, content, **k):
        sent.append((content, k))
        return "delivered"

    monkeypatch.setattr(deps["agent_manager"], "inject_message", spy)
    orbital = str(ws / "orbital")

    def ask(text):
        return asks.open_ask(orbital, text).id

    def state():
        return {a.id: a for a in asks.read_asks(orbital)}

    def send(pairs, **extra):
        body = {"content": _wire(pairs), "session_id": sid, "nonce": "n1",
                "ask_answers": [{"id": i, "answer": a} for i, _q, a in pairs], **extra}
        return tc.post(f"/api/v2/agents/{pid}/inject", json=body)

    return send, ask, state, sent, scan_id


def test_each_answered_ask_closes_in_its_own_words_and_the_rest_stay_open(tmp_path, monkeypatch):
    send, ask, state, sent, _ = _env(tmp_path, monkeypatch)
    a, b, c = ask("Which venue?"), ask("Which day?"), ask("How many?")
    r = send([(a, "Which venue?", "Hall"), (c, "How many?", "About 40\nmaybe 45")])
    assert r.status_code == 200, r.text
    now = state()
    assert (now[a].closed_by, now[a].note) == ("answer", "Hall")
    assert (now[c].closed_by, now[c].note) == ("answer", "About 40 maybe 45")
    assert now[b].is_open
    assert len(sent) == 1 and "Hall" in sent[0][0] and "About 40\nmaybe 45" in sent[0][0]


def test_the_list_wins_over_the_single_fields_sent_beside_it_for_an_older_daemon(tmp_path, monkeypatch):
    send, ask, state, _, _ = _env(tmp_path, monkeypatch)
    a, b = ask("Which venue?"), ask("Which day?")
    r = send([(a, "Which venue?", "Hall"), (b, "Which day?", "Tuesday")],
             ask_id=a, ask_answer="Hall")
    assert r.status_code == 200, r.text
    assert [state()[i].note for i in (a, b)] == ["Hall", "Tuesday"]


def test_the_single_fields_of_an_older_client_still_close_their_ask(tmp_path, monkeypatch):
    send, ask, state, _, _ = _env(tmp_path, monkeypatch)
    a, b = ask("Which venue?"), ask("Which day?")
    r = send([], content=_wire([(a, "Which venue?", "Hall")]), ask_id=a, ask_answer="Hall",
             ask_answers=None)
    assert r.status_code == 200, r.text
    assert state()[a].note == "Hall" and state()[b].is_open


def test_an_unknown_or_closed_ask_among_them_blocks_nothing(tmp_path, monkeypatch):
    send, ask, state, sent, _ = _env(tmp_path, monkeypatch)
    a, b = ask("Which venue?"), ask("Which day?")
    asks.append_event(str(tmp_path / "ws" / "orbital"), "done", b, "ticked", "user")
    r = send([(a, "Which venue?", "Hall"), (b, "Which day?", "Tuesday"), ("ffffff", "?", "x")])
    assert r.status_code == 200, r.text
    assert len(sent) == 1
    assert state()[a].note == "Hall" and state()[b].closed_by == "user"


def test_a_refused_send_leaves_its_asks_open(tmp_path, monkeypatch):
    """Nothing was delivered, so nothing is answered: the words can go again."""
    from fastapi import HTTPException
    send, ask, state, sent, _ = _env(tmp_path, monkeypatch)
    a, b, c = ask("Which venue?"), ask("Which day?"), ask("How many?")
    asks.append_event(str(tmp_path / "ws" / "orbital"), "done", c, "ticked", "user")

    async def refuse(project_id, content, **k):
        raise HTTPException(status_code=400, detail={"code": "missing_api_key"})

    from agent_os.api.routes import agents_v2
    monkeypatch.setattr(agents_v2._agent_manager, "inject_message", refuse)
    r = send([(a, "Which venue?", "Hall"), (b, "Which day?", "Tuesday"), (c, "How many?", "40")])
    assert r.status_code == 400
    now = state()
    assert now[a].is_open and now[b].is_open
    # Closed by the user before this send: it stays as it was.
    assert not now[c].is_open and now[c].closed_by == "user"


# ---- the import scan's confirm card among them ----

def test_a_yes_to_the_scan_card_beside_another_answer_still_sends_the_message(tmp_path, monkeypatch):
    """Alone, the yes is recorded and starts no run. The other answer is for
    the agent, so together they are one delivered message."""
    send, ask, state, sent, scan = _env(tmp_path, monkeypatch)
    a = ask("Which venue?")
    r = send([(scan, "这样理解对吗？", "对"), (a, "Which venue?", "Hall")])
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "delivered" and len(sent) == 1
    assert "<orbital_turn_note>" not in sent[0][0]
    assert not state()[scan].is_open and state()[a].note == "Hall"


def test_a_lone_yes_in_the_list_form_is_recorded_without_a_run(tmp_path, monkeypatch):
    send, _ask, state, sent, scan = _env(tmp_path, monkeypatch)
    r = send([(scan, "这样理解对吗？", "对")])
    assert r.json()["status"] == "recorded" and sent == []
    assert not state()[scan].is_open


def test_needs_changes_on_the_scan_card_keeps_its_note_in_the_combined_message(tmp_path, monkeypatch):
    send, ask, _state, sent, scan = _env(tmp_path, monkeypatch)
    a = ask("Which venue?")
    r = send([(a, "Which venue?", "Hall"), (scan, "这样理解对吗？", "需要改：是连载")])
    assert r.status_code == 200, r.text
    assert sent[0][0].endswith("</orbital_turn_note>")


# ---- naming ----

def test_a_session_opened_by_combined_answers_is_named_from_the_words():
    wire = _wire([("aaaaaa", "Which venue?", "Hall"), ("bbbbbb", "Which day?", "Tuesday")])
    assert _derive_name(wire) == "Hall · Tuesday"
    assert _derive_name("<attached_files>\n- a.txt (1 B)\n</attached_files>\n\n" + wire) == "Hall · Tuesday"


@pytest.mark.parametrize("text", [
    "plain words",
    'x [Answer to ask aaaaaa, already closed: "q"]\ny',
])
def test_other_first_messages_are_named_as_before(text):
    assert _derive_name(text) == text
