"""Spec 226: who may call the peer routes, through the real guard."""

import json
import time

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from agent_os import people
from agent_os.api import paired_phones
from agent_os.api.routes import people as people_routes
from agent_os.people import wire
from agent_os.people.service import MESSAGES_PATH, PeopleService
from agent_os.people.store import CONNECTED, OUTGOING
from agent_os.relay.identity import MachineIdentity
from tests.unit._people_fakes import FakeHost, Net


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_OS_PEOPLE_BASE_URL", raising=False)
    svc = PeopleService(tmp_path / "data", FakeHost(Net(), "Wang", tmp_path, ["design"]))
    svc.identity(create=True)
    monkeypatch.setattr(people, "_installed", svc)
    app = FastAPI()
    app.include_router(people_routes.router)

    @app.get("/api/v2/projects")
    async def projects():
        return {}
    app.add_middleware(paired_phones.PairingGuard)
    peer = MachineIdentity.from_seed(bytes(range(32)))
    svc.store.put_contact(wire.read_card(wire.make_card("Lin", peer.public_raw)), CONNECTED)
    with TestClient(app, client=("127.0.0.1", 5)) as client:
        yield svc, client, peer


def send(client, svc, peer, body=None, *, path=MESSAGES_PATH, to=None, now=None, method="POST",
         sent=None, extra=None):
    raw = json.dumps(body if body is not None else request_body()).encode()
    headers = wire.sign_headers(peer, to or svc.identity().id, method, path, raw, now=now)
    return client.request(method, path, content=sent or raw, headers={**headers, **(extra or {})})


def request_body(mid="msg_" + "a" * 24):
    return {"v": 1, "id": mid, "request": "req_" + "b" * 24, "kind": "request", "title": "T",
            "text": "hello"}


def test_a_contact_is_heard_once(env):
    svc, client, peer = env
    raw = json.dumps(request_body()).encode()
    headers = wire.sign_headers(peer, svc.identity().id, "POST", MESSAGES_PATH, raw)
    assert client.post(MESSAGES_PATH, content=raw, headers=headers).json() == {"status": "ok"}
    # the same bytes again, and the sender's own retry (a fresh signature)
    assert client.post(MESSAGES_PATH, content=raw, headers=headers).json() == {"status": "duplicate"}
    assert send(client, svc, peer).json() == {"status": "duplicate"}
    [r] = svc.store.requests.values()
    assert len(r["messages"]) == 1


def test_refusals(env):
    svc, client, peer = env
    stranger = MachineIdentity.from_seed(b"\7" * 32)
    raw = json.dumps(request_body()).encode()
    assert send(client, svc, stranger).status_code == 401
    assert send(client, svc, peer, sent=raw.replace(b"hello", b"hullo")).status_code == 401
    assert send(client, svc, peer, now=time.time() - 301).status_code == 401
    assert send(client, svc, peer, now=time.time() + 400).status_code == 401
    assert send(client, svc, peer, to=stranger.id).status_code == 401       # meant for another machine
    assert send(client, svc, peer, extra={wire.H_SIGNATURE: "AAAA"}).status_code == 401
    assert send(client, svc, peer, extra={wire.H_KEY: stranger.public_b64}).status_code == 401
    assert svc.store.requests == {}


@pytest.mark.parametrize("method,path", [
    ("GET", "/api/v2/projects"), ("GET", "/api/v2/people"), ("GET", "/api/v2/people/requests"),
    ("POST", "/api/v2/people/invites"), ("POST", "/api/v2/people/requests/x/start"),
    ("POST", "/mcp"), ("GET", "/"), ("GET", "/api/v2/peer/messages")])
def test_a_peer_reaches_nothing_else(env, method, path):
    svc, client, peer = env
    # From 127.0.0.1, where an unsigned caller is the computer itself.
    assert send(client, svc, peer, method=method, path=path).status_code == 403
    stranger = MachineIdentity.from_seed(b"\7" * 32)
    if path != "/":
        assert send(client, svc, stranger, method=method, path=path).status_code == 401


def test_nobody_else_uses_the_peer_routes(env):
    svc, client, _ = env
    assert client.post(MESSAGES_PATH, json=request_body()).status_code == 403
    assert client.get("/api/v2/people").status_code == 200
    assert client.patch("/api/v2/people/me", json={"name": " 林达\n"}).json()["me"]["name"] == "林达"
    assert client.get("/api/v2/people").json()["me"]["name"] == "林达"


def test_connect_needs_an_invite_and_messages_need_accept(env):
    svc, client, _ = env
    joiner = MachineIdentity.from_seed(b"\7" * 32)
    path = "/api/v2/peer/connect"
    card = wire.make_card("Zhao", joiner.public_raw)
    body = {"type": "join", "card": card}
    inv = {"id": "inv_1", "secret": "s", "team": False, "exp": time.time() + 60, "used_by": []}
    svc.store.invites["inv_1"] = inv
    bad = "inv_1." + wire.invite_proof("guess", svc.identity().id, joiner.id)
    good = "inv_1." + wire.invite_proof("s", svc.identity().id, joiner.id)
    assert send(client, svc, joiner, body, path=path).status_code == 401
    assert send(client, svc, joiner, body, path=path, extra={wire.H_INVITE: bad}).status_code == 401
    res = send(client, svc, joiner, body, path=path, extra={wire.H_INVITE: good})
    assert res.json() == {"state": "incoming"}
    assert send(client, svc, joiner).status_code == 401           # not accepted yet
    svc.store.contacts[joiner.id]["state"] = OUTGOING
    assert send(client, svc, joiner).status_code == 401


def test_an_oversize_body_is_refused(env, monkeypatch):
    svc, client, peer = env
    monkeypatch.setattr(paired_phones, "_PEER_BODY_MAX", 10)
    assert send(client, svc, peer).status_code == 413
