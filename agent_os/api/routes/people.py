# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""People (spec 226). ``/people``: the screens (this computer and the owner's
phone). ``/peer``: another person's machine, signed; ``paired_phones`` lets
such a caller reach nothing else, and lets nobody else reach these."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from agent_os import people
from agent_os.api.paired_phones import caller_of
from agent_os.people import rules
from agent_os.people.service import PeopleError

router = APIRouter(prefix="/api/v2")


def _svc():
    svc = people.current()
    if svc is None:
        raise HTTPException(status_code=503, detail={"code": "not_available"})
    return svc


def _raise(e: PeopleError):
    raise HTTPException(status_code=e.status, detail={"code": e.code})


class InviteBody(BaseModel):
    team: bool = False


class JoinBody(BaseModel):
    line: str | None = None
    code: str | None = None


class ContactPatch(BaseModel):
    name: str | None = None
    projects: list[str] | None = None
    fixed_project: str | None = None
    switches: dict[str, bool] | None = None


class MeBody(BaseModel):
    name: str | None = None
    does: str | None = None


class PlaceBody(BaseModel):
    project_id: str


@router.get("/people")
async def get_people():
    return _svc().overview()


@router.post("/people/invites")
async def make_invite(body: InviteBody | None = None):
    return await _svc().invite(team=bool(body and body.team))


@router.post("/people/join")
async def join(body: JoinBody):
    try:
        return {"contact": await _svc().join(line=body.line, code=body.code)}
    except PeopleError as e:
        _raise(e)


@router.get("/people/requests")
async def list_requests(contact: str | None = None, project: str | None = None,
                        waiting: str | None = None, open: str | None = None):
    return {"requests": _svc().list_requests(contact=contact, project=project, waiting=waiting,
                                             open_only=open in ("1", "true"))}


@router.get("/people/requests/{request_id}")
async def get_request(request_id: str):
    try:
        return rules.public(_svc().request(request_id), messages=True)
    except PeopleError as e:
        _raise(e)


_BUTTONS = {"accept": "accept", "start": "press_start", "decline": "decline",
            "deliver": "deliver", "close": "close"}


@router.post("/people/requests/{request_id}/place")
async def place_request(request_id: str, body: PlaceBody):
    try:
        return await _svc().place(request_id, body.project_id)
    except PeopleError as e:
        _raise(e)


@router.post("/people/requests/{request_id}/{action}")
async def press(request_id: str, action: str):
    if action not in _BUTTONS:
        raise HTTPException(status_code=404, detail={"code": "not_found"})
    try:
        return await getattr(_svc(), _BUTTONS[action])(request_id)
    except PeopleError as e:
        _raise(e)


@router.post("/people/{contact_id}/accept")
async def accept_contact(contact_id: str):
    try:
        return {"contact": _svc().accept_contact(contact_id)}
    except PeopleError as e:
        _raise(e)


@router.patch("/people/me")
async def edit_me(body: MeBody):
    svc = _svc()
    if body.name is not None:
        svc.set_my_name(body.name)
    if body.does is not None:
        svc.set_my_does(body.does)
    return {"me": svc.overview()["me"]}


@router.patch("/people/{contact_id}")
async def edit_contact(contact_id: str, body: ContactPatch):
    try:
        return {"contact": _svc().edit_contact(contact_id, body.model_dump(exclude_unset=True))}
    except PeopleError as e:
        _raise(e)


@router.delete("/people/{contact_id}")
async def remove_contact(contact_id: str):
    try:
        _svc().remove_contact(contact_id)
    except PeopleError as e:
        _raise(e)
    return {"status": "ok"}


def _peer(request: Request) -> tuple[str, bool]:
    """(the contact's id, whether this exact request was seen before)."""
    caller = caller_of(request)
    if caller.kind != "peer":
        raise HTTPException(status_code=403, detail={"code": "not_allowed"})
    return caller.person, bool((request.scope.get("state") or {}).get("orbital_peer_replay"))


async def _json(request: Request) -> dict:
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail={"code": "invalid"})
    return body


@router.post("/peer/connect")
async def peer_connect(request: Request):
    from agent_os.people.wire import H_INVITE
    peer_id, replay = _peer(request)
    if replay:                            # an old "removed" must not cut a new connection
        return {"state": _svc().store.contacts.get(peer_id, {}).get("state")}
    try:
        return _svc().peer_connect(peer_id, await _json(request), request.headers.get(H_INVITE))
    except PeopleError as e:
        _raise(e)


@router.post("/peer/messages")
async def peer_messages(request: Request):
    peer_id, replay = _peer(request)
    if replay:
        return {"status": "duplicate"}
    try:
        return await _svc().peer_message(peer_id, await _json(request))
    except PeopleError as e:
        _raise(e)
