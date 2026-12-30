# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Who is calling: this computer, a paired phone, or anyone else (spec 210).

The daemon listens on the Wi-Fi so a phone can open it. Until now it answered
whoever reached it; this module puts the computer in charge of who that is.
Every HTTP request and WebSocket upgrade is classified once, here, after the
Host/Origin check in ``local_callers`` and before any route:

**This computer**: the TCP peer is a loopback address or one of this machine's
own interface addresses, every ``X-Forwarded-For`` / ``X-Real-IP`` entry is too,
there is no ``Forwarded`` header, and the request did not come through the
anywhere address (spec 211: the in-process ``orbital.remote`` scope flag set by
``agent_os.relay.endpoint``, which no network caller can forge). uvicorn trusts ``X-Forwarded-For`` from a loopback
peer and rewrites the caller's address from it, so the header is read here as
well: Vite's proxy (``xfwd``) names the phone behind it. The desktop window,
the shell's own probes, workers calling ``/mcp``, agents' ``curl`` to the
sources skill, the dev Vite opened on this machine: all of them pass, with no
prompt. Gets everything.

**A paired phone**: a valid ``orbital_device`` cookie, issued when the phone
redeemed a one-time grant from the computer's QR. Acts as the user, minus the
computer-only actions (pairing and removing phones, ``/mcp``, the API docs).
Reveal in Finder, open-in-browser and System Settings are refused to it, and
API keys are hidden from it. A request through the anywhere address is
checked the same way: it gets in on the phone's own cookie only, never as this
computer.

**Anyone else**: the app's static files (so the scan screen can load) and the
grant-redeem call. HTTP answers ``401 {"detail": {"code": "not_paired"}}``;
WebSocket upgrades are refused before they are accepted.

A pairing records who and for what: ``person`` (an opaque id, today always the
owner), ``role`` (today always ``owner``) and ``scope`` (today always the whole
machine). :func:`permits` is the one place that reads them.

Remove closes the phone's open sockets: each one a paired phone opens runs
through :meth:`PairingGuard._phone_socket`, which registers a closer under the
phone's id. Remove sends close code 4401 and hands the route a disconnect, so
the route's own cleanup runs. That covers every WebSocket route, current
(``/ws``, the live browser view) and future.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import logging
import secrets
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from http.cookies import CookieError, SimpleCookie
from pathlib import Path

from agent_os.people import wire as peer_wire

logger = logging.getLogger(__name__)

COOKIE_NAME = "orbital_device"
#: 400 days, the most a browser keeps a cookie; re-sent on use (RENEW_EVERY)
#: so a phone in use never reaches it. A pairing ends only on Remove.
COOKIE_MAX_AGE = 400 * 24 * 3600
RENEW_EVERY = 24 * 3600.0
LAST_SEEN_EVERY = 60.0
GRANT_TTL = 300.0
_MAX_GRANTS = 50
CLOSE_REMOVED = 4401
#: The event stream (``/ws``) pings every 30 s and the app answers ``pong``.
#: A phone socket counts as watching only if it was heard within about two
#: ping intervals: a suspended iOS page keeps its socket registered until
#: TCP breaks, but stops answering.
WS_PING_EVERY = 30.0
WATCH_WINDOW_S = 2 * WS_PING_EVERY + 5.0
#: Where the ``/ws`` handler finds a phone socket's (phone_id, closer).
SCOPE_PHONE_SOCKET = "orbital_phone_socket"

KIND_WIFI = "wifi"
KIND_ANYWHERE = "anywhere"

OWNER_PERSON = "owner"
ROLE_OWNER = "owner"
SCOPE_MACHINE = "machine"

#: Paths only this computer may reach (any method), and the trees under
#: the last group.
_COMPUTER_ONLY_PATHS = frozenset({
    "/api/v2/pairing/wifi-grant", "/api/v2/phone/anywhere/grant",
    "/mcp", "/docs", "/redoc", "/openapi.json",
})
_COMPUTER_ONLY_TREES = ("/mcp/", "/docs/", "/redoc/")
_DEVICE_PATH_PREFIX = "/api/v2/pairing/devices/"
_REDEEM_PATH = "/api/v2/pairing/redeem"
_PEER_PREFIX = "/api/v2/peer/"
#: A peer's message with its 10 MB of files (base64) and room to spare.
_PEER_BODY_MAX = 16 * 1024 * 1024
#: Not static files: never handed to anyone else.
_APP_PREFIXES = ("/api/", "/api", "/ws", "/mcp", "/docs", "/redoc", "/openapi.json")


class WrongAddress(Exception):
    """A grant redeemed on the other address (Wi-Fi vs anywhere)."""


def _watch_clock() -> float:
    return time.monotonic()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


# ── this machine's own addresses ────────────────────────────────────────────

_own_cache: tuple[float, frozenset] = (0.0, frozenset())


def machine_addresses() -> frozenset:
    """Every address on this machine's interfaces (cached a few seconds).
    The computer opening its own Wi-Fi address reaches the daemon from that
    address, and counts as the computer."""
    global _own_cache
    now = time.monotonic()
    if now - _own_cache[0] < 5.0:
        return _own_cache[1]
    found = set()
    try:
        import psutil
        for entries in psutil.net_if_addrs().values():
            for entry in entries:
                ip = _ip(getattr(entry, "address", None))
                if ip is not None:
                    found.add(str(ip))
    except Exception:
        logger.debug("paired_phones: interface addresses unavailable", exc_info=True)
    _own_cache = (now, frozenset(found))
    return _own_cache[1]


def _ip(value):
    if not value:
        return None
    value = value.strip().split("%", 1)[0]
    if value.startswith("[") and "]" in value:
        value = value[1:value.index("]")]
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        return None
    mapped = getattr(ip, "ipv4_mapped", None)
    return mapped or ip


def _is_this_machine(value, own) -> bool:
    ip = _ip(value)
    if ip is None:
        return False
    return ip.is_loopback or str(ip) in own


# ── the store: grants in memory, phones on disk ─────────────────────────────


class PhoneStore:
    """Paired phones in ``<data dir>/paired_devices.json``; grants in memory.

    The file is a JSON list of objects, each with ``phone_id`` and
    ``paired_at`` (all v0.27.0 and earlier read or write), plus ``name``,
    ``kind`` (``wifi`` | ``anywhere`` | ``relay``, the last from the old relay
    and unable to sign in), ``secret_sha256``, ``last_seen``,
    ``person``, ``role``, ``scope`` and an empty ``public_key`` slot. The
    cookie's secret itself is never stored.

    Earlier versions kept relay-paired phones in ``~/orbital/paired_devices.json``.
    When the data-folder file does not exist yet, that file's rows are copied
    in once; the old file is left as it is.
    """

    def __init__(self, path, legacy_path=None):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._grants: dict[str, dict] = {}
        self._phones: dict[str, dict] = {}
        self._order: list[str] = []
        self._sockets: dict[str, set] = {}
        # closer -> [last heard on the event stream, page said hidden]; only
        # sockets the ``/ws`` handler reports are here (see ``watching``).
        self._heard: dict = {}
        self._seen_at: dict[str, float] = {}
        self._renewed_at: dict[str, float] = {}
        self._damaged = False
        rows = self._read(self.path)
        if rows == [] and self.path.exists():
            self._damaged = self._looks_damaged(self.path)
        if rows is None and legacy_path is not None and Path(legacy_path) != self.path:
            rows = self._read(Path(legacy_path))
            if rows:
                for row in rows:
                    row.setdefault("kind", "relay")
                self._index(rows)
                try:
                    self._save()
                except OSError:
                    logger.warning("paired_phones: could not copy %s; read again next start", legacy_path)
                return
        self._index(rows or [])

    @staticmethod
    def _read(path: Path):
        """The rows in ``path``; None when there is no file. A damaged file
        reads as an empty list, never an error."""
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError):
            logger.warning("paired_phones: could not read %s", path)
            return []
        try:
            data = json.loads(raw)
        except ValueError:
            logger.warning("paired_phones: %s is not JSON; starting empty", path)
            return []
        if not isinstance(data, list):
            return []
        return [dict(row) for row in data
                if isinstance(row, dict) and isinstance(row.get("phone_id"), str) and row["phone_id"]]

    @staticmethod
    def _looks_damaged(path: Path) -> bool:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            return True
        return not isinstance(data, list) or bool(data)

    def _index(self, rows) -> None:
        for row in rows:
            row.setdefault("kind", "wifi" if row.get("secret_sha256") else "relay")
            if row["phone_id"] not in self._phones:
                self._order.append(row["phone_id"])
            self._phones[row["phone_id"]] = row

    def _save(self) -> None:
        """Write the list atomically; raises OSError (the old file is kept)."""
        from agent_os.utils.atomic_write import atomic_write_text
        rows = [self._phones[pid] for pid in self._order if pid in self._phones]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._damaged:
            # The file could not be read: keep a copy before the first overwrite.
            import shutil
            backup = self.path.with_name(f"{self.path.name}.unreadable-{int(time.time())}")
            shutil.copy2(self.path, backup)
            self._damaged = False
            logger.warning("paired_phones: kept the unreadable %s as %s", self.path, backup.name)
        atomic_write_text(str(self.path), json.dumps(rows, indent=2), encoding="utf-8")

    def _insert(self, record: dict) -> None:
        """Add a phone, on disk first: a failed write leaves it unpaired."""
        pid = record["phone_id"]
        self._phones[pid] = record
        self._order.append(pid)
        try:
            self._save()
        except OSError:
            self._phones.pop(pid, None)
            self._order.remove(pid)
            raise

    # grants

    def issue_grant(self, person: str = OWNER_PERSON, role: str = ROLE_OWNER,
                    scope: str = SCOPE_MACHINE, kind: str = KIND_WIFI,
                    replaces: str | None = None) -> str:
        """A one-time grant, good for ``GRANT_TTL`` seconds, carrying who it
        pairs and for what. ``kind`` is the address it redeems on (``wifi``
        or ``anywhere``); ``replaces`` names a Wi-Fi phone moving over to the
        anywhere address (its pairing ends when this grant is redeemed)."""
        now = time.monotonic()
        with self._lock:
            self._grants = {g: v for g, v in self._grants.items() if v["expires"] > now}
            while len(self._grants) >= _MAX_GRANTS:
                self._grants.pop(next(iter(self._grants)))
            grant = secrets.token_urlsafe(32)
            self._grants[grant] = {"expires": now + GRANT_TTL, "person": person,
                                   "role": role, "scope": scope, "kind": kind,
                                   "replaces": replaces}
        return grant

    def anywhere_code_wait(self) -> float | None:
        """Seconds until the earliest unexpired any-network grant expires;
        None when there is none (spec 240: such a grant keeps any-network
        access on, exactly until then)."""
        now = time.monotonic()
        with self._lock:
            left = [v["expires"] - now for v in self._grants.values()
                    if v.get("kind") == KIND_ANYWHERE and v["expires"] > now]
        return min(left) if left else None

    def take_grant(self, grant: str, kind: str | None = None):
        """Use up ``grant``: its record, or None when unknown, used or
        expired. With ``kind``, a grant for the other address raises
        :class:`WrongAddress` and is NOT used up."""
        with self._lock:
            record = self._grants.get(grant) if isinstance(grant, str) else None
            if record is not None and kind is not None and record.get("kind", KIND_WIFI) != kind:
                raise WrongAddress(record.get("kind", KIND_WIFI))
            if record is not None:
                self._grants.pop(grant, None)
        if record is None or record["expires"] < time.monotonic():
            return None
        return record

    def redeem(self, grant: str, name: str = "", kind: str | None = None):
        """Use up ``grant`` and pair a new phone: ``(phone_id, cookie value)``,
        or None when the grant is unknown, used or expired."""
        record = self.take_grant(grant, kind)
        if record is None:
            return None
        return self.add_phone(record, name)

    def add_phone(self, grant_record: dict, name: str = ""):
        phone_id = "ph_" + secrets.token_hex(8)
        secret = secrets.token_urlsafe(32)
        now = _now_iso()
        replaces = grant_record.get("replaces")
        moved = self._phones.get(replaces) if replaces else None
        if moved is not None and moved.get("name"):
            name = moved["name"]
        with self._lock:
            self._insert({
                "phone_id": phone_id, "paired_at": now,
                "kind": grant_record.get("kind", KIND_WIFI),
                "name": (name or "")[:60], "secret_sha256": _sha256(secret), "last_seen": now,
                "person": grant_record["person"], "role": grant_record["role"],
                "scope": grant_record["scope"], "public_key": None,
            })
            self._renewed_at[phone_id] = time.monotonic()
            self._seen_at[phone_id] = time.monotonic()
        if moved is not None:
            # One phone, one pairing: the Wi-Fi login it moved from ends here.
            try:
                self.remove(replaces)
            except OSError:
                logger.warning("paired_phones: could not end the Wi-Fi pairing of %s", replaces)
        return phone_id, f"{phone_id}.{secret}"

    # phones

    def check(self, cookie_value: str):
        """The phone record a cookie value belongs to, or None."""
        phone_id, _, secret = (cookie_value or "").partition(".")
        if not phone_id or not secret:
            return None
        record = self._phones.get(phone_id)
        want = (record or {}).get("secret_sha256")
        if not isinstance(want, str) or not secrets.compare_digest(want, _sha256(secret)):
            return None
        return record

    def touch(self, phone_id: str) -> None:
        """Record "last used", at most once per ``LAST_SEEN_EVERY``."""
        now = time.monotonic()
        if now - self._seen_at.get(phone_id, -1e18) < LAST_SEEN_EVERY:
            return
        with self._lock:
            record = self._phones.get(phone_id)
            if record is None:
                return
            self._seen_at[phone_id] = now
            record["last_seen"] = _now_iso()
            try:
                self._save()
            except OSError:
                logger.warning("paired_phones: could not record last use")

    def renewal_due(self, phone_id: str) -> bool:
        now = time.monotonic()
        if now - self._renewed_at.get(phone_id, -1e18) < RENEW_EVERY:
            return False
        self._renewed_at[phone_id] = now
        return True

    def get(self, phone_id: str):
        return self._phones.get(phone_id)

    def has_anywhere_phone(self) -> bool:
        """An any-network phone is paired (spec 240: the one saved reason
        any-network access is on)."""
        return any(r.get("kind") == KIND_ANYWHERE for r in list(self._phones.values()))

    def remove(self, phone_id: str):
        """Forget the phone, discard every outstanding grant (of both kinds:
        a phone that had tapped the move cannot pair itself back) and close
        the phone's open sockets: ``(record, closed)``, or ``(None, 0)`` when
        there is no such phone."""
        with self._lock:
            record = self._phones.pop(phone_id, None)
            if record is None:
                return None, 0
            order = self._order
            self._order = [p for p in order if p != phone_id]
            try:
                self._save()
            except OSError:
                # Still paired on disk: stay paired here too, and say so.
                self._phones[phone_id] = record
                self._order = order
                raise
            self._grants.clear()
            closers = self._sockets.pop(phone_id, set())
            for close in closers:
                self._heard.pop(close, None)
        for close in list(closers):
            with suppress(Exception):
                close()
        return record, len(closers)

    def list_public(self) -> list[dict]:
        """The list the Phone page shows: never the secret hash."""
        out = []
        for pid in self._order:
            record = self._phones.get(pid)
            if record is None:
                continue
            row = {k: v for k, v in record.items() if k != "secret_sha256"}
            row["open_connections"] = self.open_sockets(pid)
            out.append(row)
        return out

    # open sockets

    def register_socket(self, phone_id: str, closer) -> None:
        with self._lock:
            self._sockets.setdefault(phone_id, set()).add(closer)

    def unregister_socket(self, phone_id: str, closer) -> None:
        with self._lock:
            self._heard.pop(closer, None)
            live = self._sockets.get(phone_id)
            if live is not None:
                live.discard(closer)
                if not live:
                    self._sockets.pop(phone_id, None)

    def open_sockets(self, phone_id: str) -> int:
        return len(self._sockets.get(phone_id, ()))

    def note_heard(self, phone_id: str, closer, *, hidden: bool | None = None) -> None:
        """The phone's event stream answered (a pong, any message, or the
        page saying it went hidden/visible). ``hidden`` None keeps the last
        word. Ignored for a socket that is no longer registered."""
        with self._lock:
            if closer not in self._sockets.get(phone_id, ()):
                return
            state = self._heard.setdefault(closer, [0.0, False])
            state[0] = _watch_clock()
            if hidden is not None:
                state[1] = bool(hidden)

    def watching(self, phone_id: str) -> bool:
        """The phone has the app on screen right now: an event-stream socket
        heard within ``WATCH_WINDOW_S`` whose page has not said it is
        hidden. Push skips only such a phone. Other sockets (the live browser
        view) never count: they are not pinged."""
        now = _watch_clock()
        with self._lock:
            for closer in self._sockets.get(phone_id, ()):
                state = self._heard.get(closer)
                if state is not None and not state[1] and now - state[0] <= WATCH_WINDOW_S:
                    return True
        return False


def note_event_socket(scope, message: dict | None = None) -> None:
    """Called by the ``/ws`` handler when it accepts a socket (``message``
    None) and for every message it receives. A phone's socket is marked
    heard; ``{"type": "visibility", "hidden": bool}`` records whether its
    page is on screen. A computer window's socket has no phone entry in its
    scope and is left alone. Never raises."""
    try:
        state = scope.get("state") or {}
        entry = state.get(SCOPE_PHONE_SOCKET)
        store = _store
        if not entry or store is None:
            return
        phone_id, closer = entry
        hidden = None
        if isinstance(message, dict) and message.get("type") == "visibility":
            hidden = bool(message.get("hidden"))
        store.note_heard(phone_id, closer, hidden=hidden)
    except Exception:
        logger.debug("paired_phones: note_event_socket failed", exc_info=True)


_store: PhoneStore | None = None


def configure(store: PhoneStore | None) -> None:
    global _store
    _store = store


def get_store() -> PhoneStore | None:
    return _store


# ── classification ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Caller:
    kind: str                          # "computer" | "phone" | "peer" | "anonymous"
    phone_id: str | None = None
    person: str | None = None
    role: str | None = None
    scope: str | None = None
    relayed: bool = False              # came through the anywhere address (spec 211)
    cookie: str | None = None          # the phone's cookie value, for renewal

    @property
    def is_computer(self) -> bool:
        return self.kind == "computer"


def _header_values(headers, name: bytes) -> list[str]:
    return [v.decode("latin-1") for k, v in headers if k == name]


def _device_cookie(headers):
    for raw in _header_values(headers, b"cookie"):
        jar = SimpleCookie()
        try:
            jar.load(raw)
        except CookieError:
            # One malformed pair spoils SimpleCookie's whole parse: split by hand.
            for part in raw.split(";"):
                key, _, value = part.strip().partition("=")
                if key == COOKIE_NAME and value:
                    return value
            continue
        if COOKIE_NAME in jar:
            return jar[COOKIE_NAME].value
    return None


def classify(scope, store: PhoneStore | None = None, own=None) -> Caller:
    """Who sent this HTTP request or WebSocket upgrade."""
    store = store if store is not None else _store
    headers = scope.get("headers") or []
    # Set in-process by agent_os.relay.endpoint for every request through the
    # anywhere address; a header can never set it.
    relayed = bool(scope.get("orbital.remote"))
    if peer_wire.is_signed(headers):
        # Another person's machine (spec 226). A request that claims to be one
        # is only ever that, even from this computer: a bad signature is
        # nobody, never the computer.
        from agent_os import people
        svc = people.current()
        contact = (svc.peer_of(scope) if svc is not None and scope.get("type") == "http"
                   else None)
        return (Caller(kind="peer", person=contact, relayed=relayed) if contact
                else Caller(kind="anonymous", relayed=relayed))
    own = machine_addresses() if own is None else own
    peer = (scope.get("client") or (None,))[0]
    forwarded = [h.strip() for name in (b"x-forwarded-for", b"x-real-ip")
                 for v in _header_values(headers, name) for h in v.split(",")]
    if (not relayed and not _header_values(headers, b"forwarded")
            and _is_this_machine(peer, own)
            and all(_is_this_machine(h, own) for h in forwarded)):
        return Caller(kind="computer")
    value = _device_cookie(headers)
    record = store.check(value) if (value and store is not None) else None
    if record is not None:
        return Caller(kind="phone", phone_id=record["phone_id"],
                      person=record.get("person"), role=record.get("role"),
                      scope=record.get("scope"), relayed=relayed, cookie=value)
    return Caller(kind="anonymous", relayed=relayed)


def permits(caller: Caller, scope) -> tuple[bool, int, str]:
    """``(allowed, status, code)``: the one place a caller's role and scope
    are read."""
    path = scope.get("path") or "/"
    method = (scope.get("method") or "GET").upper()
    if caller.kind == "computer":
        return True, 200, ""
    if caller.kind == "peer":
        # Another person's machine: the peer routes and nothing else.
        if scope.get("type") == "http" and method == "POST" and path.startswith(_PEER_PREFIX):
            return True, 200, ""
        return False, 403, "not_allowed"
    computer_only = (path in _COMPUTER_ONLY_PATHS or path.startswith(_COMPUTER_ONLY_TREES)
                     or (path.startswith(_DEVICE_PATH_PREFIX) and method == "DELETE"))
    if caller.kind == "phone":
        if caller.role != ROLE_OWNER or caller.scope != SCOPE_MACHINE:
            return False, 403, "not_allowed"
        if computer_only:
            return False, 403, "computer_only"
        return True, 200, ""
    if scope.get("type") == "http":
        if path == _REDEEM_PATH and method == "POST":
            return True, 200, ""
        if method in ("GET", "HEAD") and not any(
                path == p or path.startswith(p.rstrip("/") + "/") for p in _APP_PREFIXES):
            return True, 200, ""
    return False, 401, "not_paired"


def cookie_header(value: str, secure: bool = False) -> str:
    """The device cookie. Never ``Secure`` on plain http: the browser would
    drop it."""
    out = (f"{COOKIE_NAME}={value}; Path=/; Max-Age={COOKIE_MAX_AGE}; "
           f"HttpOnly; SameSite=Strict")
    return out + "; Secure" if secure else out


def caller_of(request) -> Caller:
    """The caller the guard classified (classified here when the guard did
    not run, e.g. an app without it)."""
    state = request.scope.get("state") or {}
    caller = state.get("orbital_caller")
    if isinstance(caller, Caller):
        return caller
    return classify(request.scope)


def caller_is_remote(request) -> bool:
    """Not this computer (a paired phone on Wi-Fi or through the anywhere
    address): refused the computer-only actions and shown no API keys. In an
    app without the guard (unit tests mounting one router), only the
    in-process anywhere flag counts."""
    if request.scope.get("orbital.remote"):
        return True
    state = request.scope.get("state") or {}
    caller = state.get("orbital_caller")
    return isinstance(caller, Caller) and not caller.is_computer


# ── the guard ───────────────────────────────────────────────────────────────


def _json_body(status_detail: str) -> bytes:
    return json.dumps({"detail": {"code": status_detail}}).encode()


class PairingGuard:
    """Classifies each request, refuses what the caller may not reach, renews
    a phone's cookie on use and registers a phone's sockets for Remove."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        caller = classify(scope)
        scope.setdefault("state", {})["orbital_caller"] = caller
        ok, status, code = permits(caller, scope)
        if not ok:
            return await self._refuse(scope, receive, send, status, code)
        if caller.kind == "peer":
            return await self._peer_request(scope, receive, send)
        if caller.kind != "phone":
            return await self.app(scope, receive, send)
        store = _store
        if store is not None:
            store.touch(caller.phone_id)
        if scope["type"] == "websocket":
            return await self._phone_socket(scope, receive, send, caller.phone_id, store)
        renew = store is not None and store.renewal_due(caller.phone_id)
        if not renew:
            return await self.app(scope, receive, send)
        secure = scope.get("scheme") == "https"

        async def send_renewed(message):
            if message["type"] == "http.response.start":
                message = dict(message)
                message["headers"] = list(message.get("headers") or []) + [
                    (b"set-cookie", cookie_header(caller.cookie, secure).encode("latin-1"))]
            await send(message)

        return await self.app(scope, receive, send_renewed)

    async def _peer_request(self, scope, receive, send):
        """Read the body and check it is the one that was signed, before the
        route sees any of it."""
        import hashlib
        from agent_os import people
        headers = {k: v.decode("latin-1") for k, v in scope.get("headers") or []}
        body, more = b"", True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body") or b""
            more = message.get("more_body", False)
            if len(body) > _PEER_BODY_MAX:
                return await self._refuse(scope, receive, send, 413, "too_large")
        if hashlib.sha256(body).hexdigest() != headers.get(peer_wire.H_BODY.encode()):
            return await self._refuse(scope, receive, send, 401, "not_paired")
        svc = people.current()
        scope["state"]["orbital_peer_replay"] = bool(
            svc is not None and svc.replayed(headers[peer_wire.H_SIGNATURE.encode()]))
        sent = False

        async def replay_body():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay_body, send)

    @staticmethod
    async def _refuse(scope, receive, send, status, code):
        if scope["type"] == "websocket":
            # Closing before accepting refuses the handshake (HTTP 403).
            await receive()
            await send({"type": "websocket.close", "code": 1008, "reason": code})
            return
        body = _json_body(code)
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode()),
                                (b"cache-control", b"no-store")]})
        await send({"type": "http.response.body", "body": body})

    async def _phone_socket(self, scope, receive, send, phone_id, store):
        loop = asyncio.get_running_loop()
        removed = asyncio.Event()
        closed = False

        def closer():
            # Remove may run on another thread (a test client); hand it over.
            loop.call_soon_threadsafe(removed.set)

        async def close_once():
            nonlocal closed
            if not closed:
                closed = True
                with suppress(Exception):
                    await send({"type": "websocket.close", "code": CLOSE_REMOVED, "reason": "removed"})

        async def guarded_receive():
            if not removed.is_set():
                get = asyncio.ensure_future(receive())
                stop = asyncio.ensure_future(removed.wait())
                try:
                    done, _ = await asyncio.wait({get, stop}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in (get, stop):
                        if not task.done():
                            task.cancel()
                if get in done:
                    return get.result()
            await close_once()
            return {"type": "websocket.disconnect", "code": CLOSE_REMOVED}

        async def guarded_send(message):
            if removed.is_set():
                await close_once()
                raise OSError("the phone was removed")
            await send(message)

        if store is not None:
            store.register_socket(phone_id, closer)
            # The event stream reports pongs and page visibility against
            # this socket (``note_event_socket``); push reads ``watching``.
            scope.setdefault("state", {})[SCOPE_PHONE_SOCKET] = (phone_id, closer)
        try:
            await self.app(scope, guarded_receive, guarded_send)
        finally:
            if store is not None:
                store.unregister_socket(phone_id, closer)
