# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The tunnel to the relay: a byte pipe (spec 211).

One WebSocket to ``wss://<relay>/v1/tunnel``. This machine proves it holds
the key behind its address by signing the relay's fresh challenge; the relay
derives the address from the key. Every phone connection the relay routes
here (by the TLS server name, which it cannot see past) arrives as a stream
of encrypted bytes and is joined to :class:`~agent_os.relay.endpoint.TlsEndpoint`,
where TLS ends on this machine. The relay only ever carries ciphertext.

Framing: binary messages ``[type:1][stream:4][payload]`` (see the relay's
``frames.ts``). Flow control is per stream and credit based, in both
directions: at most ``WINDOW`` unacknowledged bytes per stream and direction,
``MAX_DATA`` bytes per frame, credit granted back only after the bytes were
handed on (written into the TLS endpoint and drained, or written to the
phone's socket on the relay). That settles spec 211 §6.5:

* a 10 MB upload and the chat stream sharing the tunnel: each is its own
  stream (its own TCP connection from the phone), frames are 16 KB and
  interleave, and a stream can have at most 256 KB queued ahead of another's
  frame; the upload runs in the relay -> machine direction and the chat stream
  in the other, so they do not even share a direction;
* pacing of live-view frames: a slow phone stops granting credit, the stream
  stalls here, uvicorn's WebSocket send waits, and the live view's
  latest-frame sender drops the frames it cannot send. With the 5 fps cap
  for callers through the relay, nothing queues anywhere.

Also carries the one control message the certificate needs: the DNS-01 TXT
value for this machine's own name (``acme_txt``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import ssl
from contextlib import suppress

logger = logging.getLogger(__name__)

OPEN, DATA, END, WINDOW_T = 1, 2, 3, 4
HEADER = 5
MAX_DATA = 16 * 1024
WINDOW = 256 * 1024
ACK_EVERY = WINDOW // 4
_MAX_MESSAGE = 64 * 1024
BACKOFF_FIRST = 1.0
BACKOFF_MAX = 30.0
GIVE_UP_AFTER = 2           # failed connections before a waiting person is told


def frame(t: int, sid: int, payload: bytes = b"") -> bytes:
    return bytes([t]) + sid.to_bytes(4, "big") + payload


def window_frame(sid: int, credit: int) -> bytes:
    return frame(WINDOW_T, sid, credit.to_bytes(4, "big"))


class RelayRefused(Exception):
    """The relay closed the tunnel on purpose (bad signature, full, ...)."""


class _Stream:
    __slots__ = ("sid", "credit", "credit_ok", "inbox", "queued", "unacked",
                 "reader", "writer", "tasks", "closed")

    def __init__(self, sid: int):
        self.sid = sid
        self.credit = WINDOW
        self.credit_ok = asyncio.Event()
        self.credit_ok.set()
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.queued = 0
        self.unacked = 0
        self.reader = None
        self.writer = None
        self.tasks: list[asyncio.Task] = []
        self.closed = False


class RelayPipe:
    """Keeps the tunnel up while running; reconnects with backoff."""

    def __init__(self, relay_host: str, identity, endpoint, *, relay_port: int = 443,
                 connect_addr: tuple[str, int] | None = None, ca_file: str | None = None,
                 on_change=None):
        self.relay_host = relay_host
        self.relay_port = relay_port
        self.identity = identity
        self.endpoint = endpoint
        self.connect_addr = connect_addr
        self.ca_file = ca_file
        self.on_change = on_change or (lambda: None)
        self._ws = None
        self._streams: dict[int, _Stream] = {}
        self._task: asyncio.Task | None = None
        self._running = False
        self._ready = asyncio.Event()
        self._backoff = BACKOFF_FIRST
        self._retry_now = asyncio.Event()
        self._failed = 0                      # connections that failed or ended
        self._attempt_over = asyncio.Event()  # set when one connects, fails or ends
        self._txt_lock = asyncio.Lock()
        self._txt_waiter: asyncio.Future | None = None
        self.last_error: str | None = None
        self.refused = False

    # -- lifecycle ------------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self._ready.is_set()

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._running = True
            self._task = asyncio.ensure_future(self._run())

    async def stop(self) -> None:
        self._running = False
        ws = self._ws
        if ws is not None:
            with suppress(Exception):
                await ws.close()
        if self._task is not None:
            self._task.cancel()
            with suppress(BaseException):
                await self._task
        self._task = None
        self._close_streams()
        self._set_ready(False)

    async def wait_connected(self, timeout: float, give_up: bool = False) -> bool:
        """Wait until the tunnel is up. ``give_up``: a person is waiting, so
        try now instead of after the backoff, and stop at ``GIVE_UP_AFTER``
        failed connections. One that hangs still gets the whole ``timeout``."""
        failed_before = self._failed

        async def settled() -> None:
            while not self.connected and not (give_up and self._failed - failed_before >= GIVE_UP_AFTER):
                self._attempt_over.clear()
                await self._attempt_over.wait()

        if give_up and not self.connected:
            self._backoff = BACKOFF_FIRST
            self._retry_now.set()
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(settled(), timeout)
        return self.connected

    def _attempt_failed(self) -> None:
        self._failed += 1
        self._attempt_over.set()

    def _set_ready(self, value: bool) -> None:
        if value == self._ready.is_set():
            return
        if value:
            self._ready.set()
            self._attempt_over.set()
        else:
            self._ready.clear()
        with suppress(Exception):
            self.on_change()

    def _ssl(self) -> ssl.SSLContext:
        if self.ca_file:
            return ssl.create_default_context(cafile=self.ca_file)
        try:
            import certifi
            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            return ssl.create_default_context()

    def _note_relay_close(self, code, reason) -> bool:
        """The relay closed the tunnel with its own code (4000-4999): keep it
        as the reason. True when noted."""
        if code is not None and 4000 <= code < 5000:
            self.last_error = f"relay closed the tunnel: {code} {reason or ''}".rstrip()
            return True
        return False

    async def _run(self) -> None:
        import websockets
        from websockets.exceptions import ConnectionClosed
        while self._running:
            url = f"wss://{self.relay_host}" + (f":{self.relay_port}" if self.relay_port != 443 else "") + "/v1/tunnel"
            kwargs = dict(ssl=self._ssl(), server_hostname=self.relay_host, max_size=_MAX_MESSAGE,
                          ping_interval=20, ping_timeout=20, compression=None, open_timeout=15,
                          close_timeout=5)
            if self.connect_addr:
                kwargs.update(host=self.connect_addr[0], port=self.connect_addr[1], proxy=None)
            try:
                async with websockets.connect(url, **kwargs) as ws:
                    self._ws = ws
                    await self._handshake(ws)
                    self._backoff = BACKOFF_FIRST
                    self.last_error = None
                    self.refused = False
                    self._set_ready(True)
                    logger.info("anywhere: connected to the relay as %s", self.identity.id)
                    async for message in ws:
                        if isinstance(message, bytes):
                            self._on_frame(message)
                        else:
                            self._on_control(message)
                    # A clean close (1000/1001) ends the loop; the close
                    # frame is read from the connection, not ``close_rcvd``
                    # (absent from websockets' asyncio API, websockets >= 13).
                    code = getattr(ws, "close_code", None)
                    self._note_relay_close(code, getattr(ws, "close_reason", None))
                    logger.info("anywhere: the relay closed the tunnel (%s)", code)
            except asyncio.CancelledError:
                raise
            except RelayRefused as exc:
                self.last_error = str(exc)
                self.refused = True
                logger.warning("anywhere: the relay refused this machine: %s", exc)
            except ConnectionClosed as exc:
                # Any other close code raises out of the loop.
                rcvd = exc.rcvd
                if not self._note_relay_close(rcvd.code if rcvd else None, rcvd.reason if rcvd else None):
                    self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.info("anywhere: relay connection lost: %s", self.last_error)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.info("anywhere: relay connection lost: %s", self.last_error)
            finally:
                self._ws = None
                self._close_streams()
                self._set_ready(False)
                waiter, self._txt_waiter = self._txt_waiter, None
                if waiter is not None and not waiter.done():
                    waiter.set_exception(ConnectionError("relay connection lost"))
            if not self._running:
                break
            self._attempt_failed()
            wait = self._backoff * (0.75 + random.random() / 2)
            self._backoff = min(self._backoff * 2, BACKOFF_MAX)
            self._retry_now.clear()
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._retry_now.wait(), wait)

    async def _handshake(self, ws) -> None:
        from websockets.exceptions import ConnectionClosed
        try:
            first = json.loads(await asyncio.wait_for(ws.recv(), 15))
            if first.get("type") != "challenge" or first.get("relay") != self.relay_host:
                raise RelayRefused("unexpected challenge")
            await ws.send(json.dumps({
                "type": "hello", "public_key": self.identity.public_b64,
                "signature": self.identity.sign_challenge(self.relay_host, str(first.get("nonce", ""))),
            }))
            ready = json.loads(await asyncio.wait_for(ws.recv(), 15))
        except ConnectionClosed as exc:
            rcvd = exc.rcvd
            raise RelayRefused(f"{rcvd.code} {rcvd.reason}" if rcvd else "closed during sign-in") from exc
        if ready.get("type") != "ready" or ready.get("id") != self.identity.id:
            raise RelayRefused("the relay did not confirm this machine's address")

    # -- control ------------------------------------------------------------

    def _on_control(self, text: str) -> None:
        try:
            msg = json.loads(text)
        except ValueError:
            return
        waiter = self._txt_waiter
        if msg.get("type") in ("acme_txt_ok", "acme_txt_error") and waiter is not None and not waiter.done():
            if msg["type"] == "acme_txt_ok":
                waiter.set_result(msg)
            else:
                waiter.set_exception(RuntimeError(f"relay refused the TXT value: {msg.get('code')}"))

    async def set_txt(self, values: list[str], timeout: float = 15.0) -> None:
        """Publish the DNS-01 TXT value(s) for this machine's own name."""
        async with self._txt_lock:
            if not await self.wait_connected(timeout):
                raise ConnectionError("not connected to the relay")
            ws = self._ws
            self._txt_waiter = asyncio.get_running_loop().create_future()
            try:
                await ws.send(json.dumps({"type": "acme_txt", "values": values}))
                await asyncio.wait_for(self._txt_waiter, timeout)
            finally:
                self._txt_waiter = None

    # -- streams ------------------------------------------------------------

    async def _send(self, data: bytes) -> None:
        """Send on the tunnel. A closed tunnel is a ``ConnectionError`` (the
        stream tasks handle that); websockets' own ``ConnectionClosed`` is
        not one and would escape them."""
        from websockets.exceptions import ConnectionClosed
        ws = self._ws
        if ws is None:
            raise ConnectionError("relay connection lost")
        try:
            await ws.send(data)
        except ConnectionClosed as exc:
            raise ConnectionError("relay connection lost") from exc

    def _on_frame(self, raw: bytes) -> None:
        if len(raw) < HEADER:
            return
        t, sid, payload = raw[0], int.from_bytes(raw[1:5], "big"), raw[5:]
        if t == OPEN:
            if sid in self._streams:
                return
            s = _Stream(sid)
            self._streams[sid] = s
            s.tasks.append(asyncio.ensure_future(self._open_stream(s)))
            return
        s = self._streams.get(sid)
        if s is None:
            return
        if t == DATA:
            s.queued += len(payload)
            if s.queued > 2 * WINDOW:
                logger.warning("anywhere: relay overran stream %d; closing it", sid)
                self._end(s, notify=True)
                return
            s.inbox.put_nowait(payload)
        elif t == WINDOW_T and len(payload) == 4:
            s.credit += int.from_bytes(payload, "big")
            if s.credit > 0:
                s.credit_ok.set()
        elif t == END:
            self._end(s, notify=False)

    async def _open_stream(self, s: _Stream) -> None:
        opened = await self.endpoint.open()
        if opened is None or s.closed:
            if opened is not None:
                opened[1].close()
            self._end(s, notify=True)
            return
        s.reader, s.writer, handshake = opened
        s.tasks += [handshake, asyncio.ensure_future(self._to_endpoint(s)),
                    asyncio.ensure_future(self._to_relay(s))]

    async def _to_endpoint(self, s: _Stream) -> None:
        """Relay -> TLS endpoint, granting credit back as the bytes drain."""
        try:
            while True:
                data = await s.inbox.get()
                if data is None:
                    break
                s.writer.write(data)
                await s.writer.drain()
                s.queued -= len(data)
                s.unacked += len(data)
                if s.unacked >= ACK_EVERY:
                    credit, s.unacked = s.unacked, 0
                    await self._send(window_frame(s.sid, credit))
        except (ConnectionError, OSError):
            self._end(s, notify=True)
        except asyncio.CancelledError:
            pass

    async def _to_relay(self, s: _Stream) -> None:
        """TLS endpoint -> relay, never more than the credit the relay gave."""
        try:
            while True:
                await s.credit_ok.wait()
                data = await s.reader.read(min(MAX_DATA, max(s.credit, 1)))
                if not data:
                    break
                s.credit -= len(data)
                if s.credit <= 0:
                    s.credit_ok.clear()
                await self._send(frame(DATA, s.sid, data))
        except (ConnectionError, OSError):
            pass
        except asyncio.CancelledError:
            return
        self._end(s, notify=True)

    def _end(self, s: _Stream, notify: bool) -> None:
        if s.closed:
            return
        s.closed = True
        self._streams.pop(s.sid, None)
        s.inbox.put_nowait(None)
        if s.writer is not None:
            with suppress(Exception):
                s.writer.close()
        current = asyncio.current_task()
        for task in s.tasks:
            if task is not current and not task.done():
                task.cancel()
        if notify and self._ws is not None:
            asyncio.ensure_future(self._send_quiet(frame(END, s.sid)))

    async def _send_quiet(self, data: bytes) -> None:
        with suppress(Exception):
            await self._send(data)

    def _close_streams(self) -> None:
        for s in list(self._streams.values()):
            self._end(s, notify=False)
        self._streams.clear()

    @property
    def open_streams(self) -> int:
        return len(self._streams)
