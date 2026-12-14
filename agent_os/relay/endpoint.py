# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The TLS endpoint that every phone connection through the relay ends at.

Each relay stream is joined to a fresh in-process TLS server connection: a
socket pair, one end handed to uvicorn's own HTTP/WebSocket protocol behind
``loop.connect_accepted_socket(ssl=...)`` with this machine's certificate,
the other end pumped to and from the relay. There is no listening port: no
program on this machine (or anywhere) can reach this endpoint except through
the relay stream, and the TLS keys never leave this process.

Every request that arrives here is **remote**: :class:`RemoteApp` marks the
ASGI scope (``scope["orbital.remote"] = True``, client ``("relay", 0)``), so
the spec 210 guard never counts it as this machine and it gets in only on a
valid device cookie. It also answers ``421 Misdirected Request`` to any
``Host`` that is not this machine's own anywhere name (a request meant for
another machine is never served here, whatever the TLS layer did).
"""

from __future__ import annotations

import asyncio
import logging
import socket
import ssl
from contextlib import suppress

logger = logging.getLogger(__name__)

REMOTE_SCOPE_KEY = "orbital.remote"
_SOCKBUF = 256 * 1024


def is_remote_scope(scope) -> bool:
    return bool(scope.get(REMOTE_SCOPE_KEY))


def _host_of(headers) -> str | None:
    for name, value in headers or []:
        if name == b"host":
            host = value.decode("latin-1").strip().lower()
            if host.startswith("["):
                return host
            return host.rsplit(":", 1)[0] if ":" in host else host
    return None


class RemoteApp:
    """Marks every request as remote and refuses a foreign ``Host`` (421)."""

    def __init__(self, app, host_getter):
        self.app = app
        self._host = host_getter

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return  # no lifespan for per-stream connections
        scope = dict(scope)
        scope[REMOTE_SCOPE_KEY] = True
        scope["client"] = ("relay", 0)
        want = self._host()
        if not want or _host_of(scope.get("headers")) != want:
            if scope["type"] == "websocket":
                await receive()
                await send({"type": "websocket.close", "code": 1008, "reason": "misdirected"})
                return
            body = b'{"detail":{"code":"misdirected"}}'
            await send({"type": "http.response.start", "status": 421,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"content-length", str(len(body)).encode()),
                                    (b"connection", b"close")]})
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)


def server_context(cert_file: str, key_file: str, host: str) -> ssl.SSLContext:
    """TLS server context for ``host`` only (HTTP/1.1, TLS 1.2+)."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(cert_file, key_file)
    ctx.set_alpn_protocols(["http/1.1"])

    def _check_name(_sslobj, server_name, _ctx):
        if (server_name or "").lower() != host:
            return ssl.ALERT_DESCRIPTION_UNRECOGNIZED_NAME
        return None

    ctx.sni_callback = _check_name
    return ctx


class TlsEndpoint:
    """Joins relay streams to uvicorn's protocol under this machine's TLS."""

    def __init__(self, asgi_app, host_getter):
        import uvicorn
        from uvicorn.server import ServerState

        self.host_getter = host_getter
        self._ctx: ssl.SSLContext | None = None
        # Same HTTP/WebSocket protocol classes as the main server ("auto"),
        # so the packaged app needs no extra modules. No proxy headers (no
        # forwarded header is ever trusted here), no lifespan, no logging
        # reconfiguration.
        self._config = uvicorn.Config(
            RemoteApp(asgi_app, host_getter), lifespan="off", proxy_headers=False,
            log_config=None, access_log=False, server_header=False,
            timeout_keep_alive=30,
        )
        self._config.load()
        self._state = ServerState()

    @property
    def ready(self) -> bool:
        return self._ctx is not None

    def set_certificate(self, cert_file: str, key_file: str, host: str) -> None:
        """Use this certificate for new connections (renewal swaps it here;
        open connections keep theirs)."""
        self._ctx = server_context(cert_file, key_file, host)

    def clear_certificate(self) -> None:
        self._ctx = None

    async def open(self):
        """A new connection: ``(reader, writer)`` of the relay side of the
        socket pair, and the task completing the TLS handshake. None when no
        certificate is loaded."""
        ctx = self._ctx
        if ctx is None:
            return None
        loop = asyncio.get_running_loop()
        inner, outer = socket.socketpair()
        for s in (inner, outer):
            s.setblocking(False)
            with suppress(OSError):
                s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, _SOCKBUF)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, _SOCKBUF)
        reader, writer = await asyncio.open_connection(sock=outer, limit=_SOCKBUF)
        config, state = self._config, self._state

        def protocol():
            return config.http_protocol_class(config=config, server_state=state,
                                              app_state={}, _loop=loop)

        async def serve():
            try:
                await loop.connect_accepted_socket(protocol, sock=inner, ssl=ctx,
                                                   ssl_handshake_timeout=20)
            except (ssl.SSLError, OSError, asyncio.TimeoutError, ConnectionError) as exc:
                logger.debug("anywhere: TLS handshake failed: %s", exc)
                with suppress(Exception):
                    inner.close()
                writer.close()

        return reader, writer, asyncio.ensure_future(serve())

    def close_all(self) -> None:
        for conn in list(self._state.connections):
            with suppress(Exception):
                conn.shutdown()

    @property
    def open_connections(self) -> int:
        return len(self._state.connections)
