# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Only this machine's own callers drive the daemon.

The daemon has no login: it listens on loopback (and on the LAN, for the
phone-testing workflow) and trusts whoever reaches it. A browser reaches it
on behalf of any page the user has open, so two things are checked on every
HTTP request and every WebSocket handshake, before any route runs:

**Host** (the DNS-rebinding check). A page served from ``evil.example`` whose
name is then re-pointed at 127.0.0.1 talks to the daemon "same-origin": no
CORS, no ``Origin`` on a GET. Its requests still say ``Host: evil.example``.
Let through: no Host at all (no browser sends that), ``localhost`` and
``*.localhost``, any IP literal (a re-pointed page's Host is always a name),
and the names in ``AGENT_OS_ALLOWED_HOSTS`` (comma separated; a bare name,
``name:port`` or a full origin, of which the name is kept). A request through
the anywhere address (spec 211, ``scope["orbital.remote"]``) has already had
its ``Host`` checked against this machine's own anywhere name by
``agent_os.relay.endpoint`` (421 otherwise); its ``Origin`` is checked here
like any other.

**Origin** (the cross-site check). A browser states the page in ``Origin`` on
every cross-origin fetch, every POST and every WebSocket handshake. Let
through: no ``Origin`` (curl, scripts, the desktop shell's own probes, the
workers' calls to ``/mcp``); a loopback origin
(the packaged window at ``http://127.0.0.1:<port>``, Vite on
``127.0.0.1:5173``); an origin equal to the request's own ``Host`` (the dev
UI opened by this machine's LAN address: Vite's proxy passes ``Host``
unchanged); an allowlisted name. Everything else is refused, ``null`` (a
sandboxed frame, a ``file://`` page) included, and safe methods included:
the project list and file contents are what a foreign page would read.

One more, for what carries no ``Origin``: a tag on a foreign page
(``<img src="http://127.0.0.1:8000/api/…">``) is a cross-site GET without
one. Browsers mark it ``Sec-Fetch-Site: cross-site``; that is refused unless
it is a navigation (a link, or a sign-in redirect landing on the app, whose
answer no page can read).

One narrow allowance, for an HTML file previewed in the side panel
(2026-12-18). The panel's frame loads the page from
``/api/v2/projects/<id>/[sessions/<id>/]files/page/<path>``, which answers
``Content-Security-Policy: sandbox allow-scripts``: the page has an opaque
origin, so its own loads of its pictures, stylesheets and scripts arrive as
``Sec-Fetch-Site: cross-site`` with no ``Origin`` (an ``<img>``), or with
``Origin: null`` (a module script; a font in Chromium). Chromium sends no
``Referer`` from such a page, so nothing tells them from a foreign page's
tags but the route. On that route alone, GET/HEAD only, the guard lets
through: a cross-site load without ``Origin``; and ``Origin: null`` when the
browser-set ``Sec-Fetch-Dest`` is ``script``, ``style`` or ``font`` (the
route then names ``null`` back). No script can read bytes either way: a
no-cors answer is opaque, and those destinations reach no script.
``fetch()`` from the page (dest ``empty``) stays refused, as does every
other route. A foreign page would also need the project's random id.

A refused HTTP request is answered 403 with no CORS header; a refused
WebSocket is closed before it is accepted (the client sees the handshake
fail). CORS answers with the same rule instead of ``*``: a loopback or
allowlisted origin is named back, nothing else is.

The rule is not weaker than ``files_v2._origin_is_local`` (the route-local
check on open-in-browser): the Origin half is the same rule plus the
allowlist, and the Host half is new.

Not a login: any program on this machine, and any page served from a
loopback port, is still one of this machine's own callers.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from starlette.middleware.cors import CORSMiddleware

logger = logging.getLogger(__name__)

ALLOWED_HOSTS_ENV = "AGENT_OS_ALLOWED_HOSTS"

# The Host that in-process test clients state (Starlette's TestClient, and
# the suite's httpx clients). Let through only while pytest is running a
# test (it exports PYTEST_CURRENT_TEST for exactly that long): the packaged
# app and a dev daemon never have it, so production gains no extra name.
_TEST_CLIENT_HOSTS = frozenset({"testserver", "test", "t"})
_PYTEST_ENV = "PYTEST_CURRENT_TEST"


@dataclass(frozen=True)
class Rules:
    """The extra names let through, lower-case, no port."""

    hosts: frozenset = frozenset()


def _name_of(entry: str) -> str | None:
    """The host name of one allowlist entry: ``name``, ``name:port``,
    ``[v6]:port`` or a full origin / URL."""
    entry = entry.strip()
    if not entry:
        return None
    if "://" in entry:
        try:
            host = urlsplit(entry).hostname
        except ValueError:
            return None
        return host.lower().rstrip(".") if host else None
    parsed = _split_host(entry)
    return parsed[0] if parsed else None


def rules_from_env(environ=None) -> Rules:
    """``AGENT_OS_ALLOWED_HOSTS``."""
    environ = os.environ if environ is None else environ
    names = set()
    for entry in (environ.get(ALLOWED_HOSTS_ENV) or "").split(","):
        name = _name_of(entry)
        if name:
            names.add(name)
    return Rules(hosts=frozenset(names))


def _split_host(value: str) -> tuple[str, int | None] | None:
    """``(hostname, port)`` of a Host header value (or ``host[:port]``),
    hostname lower-case without a trailing dot; None when it is not one."""
    value = value.strip()
    if not value or any(c.isspace() or c in ",/\\@?#" for c in value):
        return None
    port: int | None = None
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            return None
        host, rest = value[1:end], value[end + 1:]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit():
                return None
            port = int(rest[1:])
        try:
            ipaddress.IPv6Address(host)
        except ValueError:
            return None
        return host.lower(), port
    if value.count(":") == 1:
        host, _, p = value.partition(":")
        if not p.isdigit():
            return None
        port = int(p)
    elif ":" in value:
        return None                     # a bare IPv6 address is written in brackets
    else:
        host = value
    host = host.lower()
    if host.endswith("."):
        host = host[:-1]
    return (host, port) if host else None


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def is_loopback(host: str) -> bool:
    """``localhost``, ``*.localhost``, or a loopback address."""
    host = host.lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def host_allowed(host_header: str | None, rules: Rules) -> bool:
    """Whether a request's ``Host`` is one this daemon is reached by."""
    if host_header is None or not host_header.strip():
        return True                     # no browser omits it
    parsed = _split_host(host_header)
    if parsed is None:
        return False
    host = parsed[0]
    if host == "localhost" or host.endswith(".localhost") or _is_ip(host) or host in rules.hosts:
        return True
    return host in _TEST_CLIENT_HOSTS and _PYTEST_ENV in os.environ


def origin_allowed(origin: str, host_header: str | None, rules: Rules) -> bool:
    """Whether one ``Origin`` value is a page of this machine's own."""
    try:
        parts = urlsplit(origin.strip())
        host, port = parts.hostname, parts.port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not host:
        return False
    host = host.lower().rstrip(".")
    if is_loopback(host) or host in rules.hosts:
        return True
    own = _split_host(host_header) if host_header else None
    if own is None:
        return False
    default = 443 if parts.scheme == "https" else 80
    return own[0] == host and (own[1] or default) == (port or default)


#: The side panel's HTML page route (``files_v2.page_file``), project
#: folder or worktree session.
_PAGE_ROUTE = re.compile(r"^/api/v2/projects/[^/]+/(?:sessions/[^/]+/)?files/page/")
#: What an opaque-origin page loads with ``Origin: null`` that no script can
#: read the bytes of: a module script, a crossorigin stylesheet, a font.
PAGE_CORS_DESTS = frozenset({"script", "style", "font"})


def page_load_allowed(path: str, method: str | None) -> bool:
    """Whether a request is a GET/HEAD of the side panel's page route."""
    return method in ("GET", "HEAD") and bool(_PAGE_ROUTE.match(path or ""))


def check(headers, rules: Rules, host_verified: bool = False,
          path: str = "", method: str | None = None) -> tuple[bool, str]:
    """``(allowed, reason)`` for a request's raw ASGI headers (``[(name,
    value), …]`` in bytes, names lower-case). ``host_verified``: the Host was
    already matched to this machine's anywhere name (spec 211). ``path`` and
    ``method`` (HTTP only) admit the page route's own loads."""
    hosts: list[str] = []
    origins: list[str] = []
    site = mode = dest = ""
    for name, value in headers:
        if name == b"host":
            hosts.append(value.decode("latin-1"))
        elif name == b"origin":
            origins.append(value.decode("latin-1"))
        elif name == b"sec-fetch-site":
            site = value.decode("latin-1").strip().lower()
        elif name == b"sec-fetch-mode":
            mode = value.decode("latin-1").strip().lower()
        elif name == b"sec-fetch-dest":
            dest = value.decode("latin-1").strip().lower()
    if len(hosts) > 1:
        return False, "more than one Host"
    host = hosts[0] if hosts else None
    if not host_verified and not host_allowed(host, rules):
        return False, "Host is not this machine"
    page = page_load_allowed(path, method)
    for origin in origins:
        if origin_allowed(origin, host, rules):
            continue
        if page and len(origins) == 1 and origin.strip() == "null" and dest in PAGE_CORS_DESTS:
            continue
        return False, "Origin is not this machine"
    if not origins and site == "cross-site" and mode != "navigate" and not page:
        return False, "cross-site load"
    return True, ""


_REFUSED = json.dumps({"detail": "Orbital only answers this computer's own pages and programs"}).encode()
_logged: set = set()


def _note(scope, headers, why: str) -> None:
    """One log line per distinct (host, origin), bounded."""
    seen = {k: v.decode("latin-1")[:120] for k, v in headers if k in (b"host", b"origin")}
    key = (seen.get(b"host"), seen.get(b"origin"), why)
    if key in _logged or len(_logged) >= 200:
        return
    _logged.add(key)
    logger.warning("Refused %s %s: %s (Host=%r Origin=%r). To let a name in, list it in %s.",
                   scope.get("type"), scope.get("path"), why, key[0], key[1], ALLOWED_HOSTS_ENV)


class LocalCallersMiddleware:
    """Refuses, before any route or other middleware, an HTTP request or a
    WebSocket handshake that ``check`` does not let through."""

    def __init__(self, app, rules: Rules | None = None):
        self.app = app
        self.rules = rules if rules is not None else rules_from_env()

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = scope.get("headers") or []
        ok, why = check(headers, self.rules, host_verified=bool(scope.get("orbital.remote")),
                        path=scope.get("path") or "", method=scope.get("method"))
        if ok:
            return await self.app(scope, receive, send)
        _note(scope, headers, why)
        if scope["type"] == "websocket":
            # Closing before accepting refuses the handshake (HTTP 403).
            await receive()
            await send({"type": "websocket.close", "code": 1008, "reason": "forbidden"})
            return
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(_REFUSED)).encode()),
                                (b"vary", b"Origin")]})
        await send({"type": "http.response.body", "body": _REFUSED})


class _LocalCORS(CORSMiddleware):
    """CORS by the same rule: a loopback or allowlisted origin is named
    back, nothing else is (an origin equal to the Host is same-origin and
    needs no CORS header)."""

    def __init__(self, app, rules: Rules, **kwargs):
        super().__init__(app, allow_origins=[], **kwargs)
        self._rules = rules

    def is_allowed_origin(self, origin: str) -> bool:
        return origin_allowed(origin, None, self._rules)


def add_cors(app, rules: Rules) -> None:
    """What the daemon's CORS was, minus ``allow_origins=["*"]``."""
    app.add_middleware(_LocalCORS, rules=rules, allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["X-Total-Count"])


def add_guard(app, rules: Rules) -> None:
    """Add last, so it is the outermost middleware."""
    app.add_middleware(LocalCallersMiddleware, rules=rules)


def install(app, environ=None) -> Rules:
    """CORS and the guard on ``app``; returns the rules read from the
    environment."""
    rules = rules_from_env(environ)
    add_cors(app, rules)
    add_guard(app, rules)
    return rules
