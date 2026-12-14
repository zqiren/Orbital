# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test helper: a request through the anywhere address (spec 211).

``agent_os.relay.endpoint.RemoteApp`` sets ``scope["orbital.remote"]`` in
process for every request that came through the relay; no header can. This
wrapper does the same for a TestClient's app.
"""

from fastapi.testclient import TestClient


class RemoteFlag:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            scope = dict(scope)
            scope["orbital.remote"] = True
        await self.app(scope, receive, send)


def remote_client(client: TestClient, **kw) -> TestClient:
    """The same app as ``client``, every request marked as through the relay."""
    return TestClient(RemoteFlag(client.app), **kw)
