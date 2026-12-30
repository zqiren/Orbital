# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""What ``PeopleService`` needs from the daemon: projects, sessions, the
user's name and the network. A session is started and written to through the
same two route handlers the Workbench uses (``new_session``, ``inject``)."""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import os

from agent_os.api.daemon_rows import row_meta
from agent_os.people import wire

logger = logging.getLogger(__name__)

HTTP_TIMEOUT_S = 30.0
ORBITAL = "orbital"
#: Worker transports that can be held to reading only (``set_read_only``).
READ_ONLY_TRANSPORTS = frozenset({"sdk", "codex-appserver"})


def computer_user_name() -> str:
    """The name the user gave this computer's account."""
    try:
        import pwd
        name = pwd.getpwuid(os.getuid()).pw_gecos.split(",")[0].strip()
        if name:
            return name
    except Exception:  # noqa: BLE001 — Windows has no pwd
        pass
    import getpass
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return ""


def rendezvous_url() -> str | None:
    """Where short codes are exchanged: the environment's, else the relay
    this build already uses for the phone address (none: no codes)."""
    url = (os.environ.get("AGENT_OS_PEOPLE_RENDEZVOUS_URL") or "").strip().rstrip("/")
    if url:
        return url
    from agent_os.relay.anywhere import AnywhereConfig
    cfg = AnywhereConfig.from_env()
    return f"https://{cfg.relay_host}:{cfg.relay_port}/people" if cfg else None


class DaemonHost:
    def __init__(self, *, project_store, agent_manager, sub_agent_manager, ws_manager,
                 agent_registry=None, anywhere=None):
        self._projects = project_store
        self._am = agent_manager
        self._sam = sub_agent_manager
        self._ws = ws_manager
        self._registry = agent_registry
        self._anywhere = anywhere            # callable -> AnywhereManager | None

    def broadcast(self, event: dict) -> None:
        try:
            self._ws.broadcast_global(event)
        except Exception:  # noqa: BLE001 — a screen refetches on its next event
            logger.warning("people: broadcast failed", exc_info=True)

    # the person and the machine

    def my_name(self) -> str:
        return (os.environ.get("AGENT_OS_PEOPLE_NAME") or "").strip() or computer_user_name()

    def zone(self) -> str | None:
        m = self._anywhere() if self._anywhere else None
        return m.config.zone if m is not None and m.config else None

    def cut_off(self) -> str | None:
        """Why other computers cannot reach this one now (a reason of
        ``relay/anywhere.py``); None: they can, or it is turning on."""
        m = self._anywhere() if self._anywhere else None
        if m is None or not m.available:
            return "not_configured"
        if m.state == "turning_on" or m.relay_connected and m.state == "on":
            return None
        return m.reason or "relay_unreachable"

    async def turn_on(self) -> None:
        """Someone will call this computer: connect now."""
        m = self._anywhere() if self._anywhere else None
        if m is not None:
            await m.turn_on()

    async def check_reach(self) -> None:
        """A person is gone: is anyone left who calls this computer?"""
        m = self._anywhere() if self._anywhere else None
        if m is not None:
            await m.check()

    # projects

    def project(self, project_id: str) -> dict | None:
        return self._projects.get_project(project_id) if project_id else None

    def workspace(self, project_id: str) -> str:
        return (self.project(project_id) or {}).get("workspace") or ""

    async def pick_project(self, text: str, allowed: list[str]) -> str | None:
        from agent_os.api.routes import workbench
        picked = await workbench.pick_project(text, only=set(allowed))
        return picked.get("project_id") if picked.get("by") in ("model", "agent") else None

    # agents

    def can_hold(self, agent: str) -> bool:
        """This agent can be kept from changing anything before Start."""
        if agent == ORBITAL:
            return True
        from agent_os.daemon_v2.connector_sharing import transport_kind
        manifest = self._registry.get(agent) if self._registry else None
        return manifest is not None and transport_kind(manifest) in READ_ONLY_TRANSPORTS

    async def reading_agent(self, project_id: str, preferred: str | None) -> str | None:
        """Who runs a request's session: the asking chat's agent, else the
        project's own choice; an agent that cannot be held to reading gives
        way to one that can. None when there is no such agent here."""
        def pick() -> str | None:
            ready = self._am.manager_ready(project_id)
            workers = list(self._am.available_worker_slugs(project_id) or [])
            first = preferred or self._am.effective_pinned_target(project_id) or ORBITAL
            for agent in (first, *([ORBITAL] if ready else []), *workers):
                usable = ready if agent == ORBITAL else agent in workers
                if usable and self.can_hold(agent):
                    return agent
            return None
        return await asyncio.to_thread(pick)

    # sessions

    async def new_session(self, project_id: str) -> str:
        from agent_os.api.routes import agents_v2
        return (await agents_v2.new_session(project_id))["session_id"]

    async def session_exists(self, project_id: str, session_id: str) -> bool:
        if self.project(project_id) is None:
            return False
        return await asyncio.to_thread(self._am.session_has_messages, project_id, session_id)

    async def _agent_of(self, project_id: str, session_id: str, fallback: str | None) -> str:
        """Who the chat talks to now (the user may have switched it)."""
        session = await asyncio.to_thread(self._am.resolve_session_for_read, project_id, session_id)
        if session is None:
            return fallback or ORBITAL
        return getattr(session, "pinned_target", None) or ORBITAL

    def _attachments(self, project_id: str, files) -> list[dict]:
        root = self.workspace(project_id)
        return [{"path": f.replace(os.sep, "/"), "size": os.path.getsize(os.path.join(root, f)),
                 "mime": mimetypes.guess_type(f)[0] or "application/octet-stream"}
                for f in files or []][:10]

    async def run(self, project_id: str, session_id: str, text: str, meta: dict, *,
                  files=None, agent: str | None = None) -> None:
        """Send ``text`` into the session; its agent runs (or queues it)."""
        from agent_os.api.routes import agents_v2
        # A message into a chat that waits on the user's approval would
        # answer that approval with no: wait for the user.
        while getattr(self._am.get_session(project_id, session_id=session_id),
                      "_paused_for_approval", False) is True:
            await asyncio.sleep(2)
        who = await self._agent_of(project_id, session_id, agent)
        target = None if who == ORBITAL else who
        with row_meta(meta):
            await agents_v2.inject_message(project_id, agents_v2.InjectRequest(
                content=text, target=target, pinned=target is not None, session_id=session_id,
                attachments=self._attachments(project_id, files) or None))

    async def busy(self, project_id: str, session_id: str) -> bool:
        """Its agent is at work, has a message queued, or waits on the user's
        approval."""
        if session_id in self._sam.running_session_ids(project_id):
            return True
        session = self._am.get_session(project_id, session_id=session_id)
        return (self._am.is_running(project_id, session_id=session_id)
                or getattr(session, "_paused_for_approval", False) is True)

    async def note(self, project_id: str, session_id: str, text: str, meta: dict, *,
                   files=None, agent: str | None = None, first: bool = False) -> None:
        """Write ``text`` into the session without running anyone. The next
        run sees it: the manager in its history, a worker in the recap."""
        from agent_os.api.routes._attachment_formatter import _RefAttachment, format_prefix
        row = {"role": "user", "content": text, "source": "user", "_meta": meta}
        attachments = self._attachments(project_id, files)
        if attachments:
            row["content"] = format_prefix([_RefAttachment(**a) for a in attachments]) + text
            row["attachments"] = attachments
        if first and agent and agent != ORBITAL:
            row["target"] = agent         # pins the new session to it
        await self._am.persist_mention_message(project_id, session_id, row)

    def name_session(self, project_id: str, session_id: str, name: str) -> None:
        """The session list shows who and what, not the first lines."""
        try:
            self._am.rename_session(project_id, session_id, name)
        except Exception:  # noqa: BLE001 — a name is a nicety
            logger.info("people: could not name %s", session_id, exc_info=True)

    async def mark(self, project_id: str, session_id: str, text: str, meta: dict) -> None:
        """A system row in a chat: where something happened, for the screen."""
        await self._am.persist_mention_message(project_id, session_id, {
            "role": "system", "source": "daemon", "content": text,
            "_meta": {**meta, "suppress_wake": True}})

    # network

    async def http_post(self, url: str, raw: bytes, headers: dict, *, direct: bool) -> tuple[int, dict]:
        import httpx
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_S, trust_env=not direct,
                                     follow_redirects=False) as client:
            res = await client.post(url, content=raw, headers=headers)
        try:
            data = res.json()
        except ValueError:
            data = {}
        return res.status_code, data if isinstance(data, dict) else {}

    async def rendezvous_put(self, name: str, blob: str, ttl_s: int) -> bool:
        import httpx
        base = rendezvous_url()
        if not base:
            return False
        async with httpx.AsyncClient(timeout=8.0, trust_env=not wire.dev_base_url()) as client:
            res = await client.put(f"{base}/{name}", json={"blob": blob, "ttl": ttl_s})
        return res.status_code in (200, 201, 204)

    async def rendezvous_get(self, name: str) -> str | None:
        import httpx
        base = rendezvous_url()
        if not base:
            raise ConnectionError("no rendezvous in this build")
        async with httpx.AsyncClient(timeout=8.0, trust_env=not wire.dev_base_url()) as client:
            res = await client.get(f"{base}/{name}")
        if res.status_code == 404:
            return None
        res.raise_for_status()
        return str(res.json().get("blob") or "") or None
