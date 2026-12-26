# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Large JSON API answers reach a phone gzipped; nothing else changes.

Driven at the ASGI level, message by message, so "untouched" means the very
messages the app sent and a stream's chunks are seen arriving one by one.
"""

from __future__ import annotations

import asyncio
import gzip
import json

import pytest
from starlette.datastructures import Headers

from agent_os.api import paired_phones
from agent_os.api.middleware import (
    GZIP_MIN_BYTES, RelayRedactionMiddleware, RemoteJsonGzipMiddleware,
)

BIG = json.dumps([{"session_id": f"s{i}", "title": "a chat"} for i in range(200)]).encode()
JSON_TYPE = (b"content-type", b"application/json")


def _scope(*, remote=True, path="/api/v2/x", method="GET", encoding="gzip, br", headers=()):
    raw = [(b"host", b"x"), *headers]
    if encoding is not None:
        raw.append((b"accept-encoding", encoding.encode()))
    scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(),
             "query_string": b"", "headers": raw, "client": ("127.0.0.1", 1),
             "server": ("127.0.0.1", 8000), "scheme": "http", "http_version": "1.1"}
    if remote:
        scope["orbital.remote"] = True
    return scope


def _answer(*bodies, status=200, headers=(JSON_TYPE,)):
    """The ASGI messages of one response; every body but the last says more."""
    size = sum(len(b) for b in bodies)
    return [{"type": "http.response.start", "status": status,
             "headers": [*headers, (b"content-length", str(size).encode())]},
            *({"type": "http.response.body", "body": b, "more_body": i < len(bodies) - 1}
              for i, b in enumerate(bodies))]


async def _receive():
    return {"type": "http.request", "body": b"", "more_body": False}


def _run(scope, messages):
    """What comes out, and how much was out after each message went in."""
    out, progress = [], []

    async def app(_scope, _receive, send):
        for message in messages:
            await send(message)
            progress.append(len(out))

    async def send(message):
        out.append(message)

    asyncio.run(RemoteJsonGzipMiddleware(app)(scope, _receive, send))
    return out, progress


def test_a_phone_gets_the_same_json_gzipped():
    out, _ = _run(_scope(), _answer(BIG, headers=[JSON_TYPE, (b"vary", b"Origin"),
                                                  (b"x-total-count", b"200")]))
    start, body = out
    headers = Headers(raw=start["headers"])
    assert gzip.decompress(body["body"]) == BIG
    assert len(body["body"]) < len(BIG) / 4
    assert headers["content-encoding"] == "gzip"
    assert headers.getlist("content-length") == [str(len(body["body"]))]
    assert headers.getlist("vary") == ["Origin, Accept-Encoding"]
    assert headers["content-type"] == "application/json"
    assert headers["x-total-count"] == "200"


@pytest.mark.parametrize("before,after", [
    ([], "Accept-Encoding"),
    ([b"accept-encoding, Origin"], "accept-encoding, Origin"),
    ([b"Origin", b"Cookie"], "Origin, Cookie, Accept-Encoding"),
    ([b"*"], "*"),
])
def test_vary_is_merged(before, after):
    out, _ = _run(_scope(), _answer(BIG, headers=[JSON_TYPE, *((b"vary", v) for v in before)]))
    assert Headers(raw=out[0]["headers"]).getlist("vary") == [after]


def test_a_content_type_with_a_charset_and_a_post_count_too():
    out, _ = _run(_scope(method="POST"),
                  _answer(BIG, headers=[(b"content-type", b"application/json; charset=utf-8")]))
    assert gzip.decompress(out[1]["body"]) == BIG


@pytest.mark.parametrize("scope", [
    pytest.param(_scope(remote=False), id="this computer"),
    pytest.param(_scope(encoding=None), id="no accept-encoding"),
    pytest.param(_scope(encoding="br"), id="gzip not accepted"),
    pytest.param(_scope(encoding="gzip;q=0"), id="gzip refused"),
    pytest.param(_scope(method="HEAD"), id="HEAD"),
    pytest.param(_scope(headers=[(b"range", b"bytes=0-")]), id="range request"),
    pytest.param(_scope(path="/mcp"), id="the MCP endpoint"),
    pytest.param(_scope(path="/assets/data.json"), id="static file"),
])
def test_requests_left_alone(scope):
    sent = _answer(BIG)
    assert _run(scope, sent)[0] == sent


@pytest.mark.parametrize("sent", [
    pytest.param(_answer(b"x" * (GZIP_MIN_BYTES - 1)), id="small"),
    pytest.param(_answer(BIG, status=404), id="404"),
    pytest.param(_answer(BIG, status=206), id="206"),
    pytest.param(_answer(b"", status=304), id="304"),
    pytest.param(_answer(b"", status=204, headers=[]), id="204"),
    pytest.param(_answer(BIG, headers=[(b"content-type", b"text/plain")]), id="not json"),
    pytest.param(_answer(gzip.compress(BIG), headers=[JSON_TYPE, (b"content-encoding", b"gzip")]),
                 id="already encoded"),
    pytest.param(_answer(BIG, headers=[JSON_TYPE, (b"accept-ranges", b"bytes"),
                                       (b"etag", b'"1-2"')]), id="a .json file"),
    pytest.param(_answer(BIG, headers=[JSON_TYPE, (b"content-disposition", b"attachment")]),
                 id="a download"),
    pytest.param(_answer()[:1], id="no body message at all"),
])
def test_responses_left_alone(sent):
    assert _run(_scope(), sent)[0] == sent


@pytest.mark.parametrize("media_type", [b"application/json", b"text/event-stream",
                                        b"application/x-ndjson"])
def test_a_stream_passes_chunk_by_chunk(media_type):
    sent = _answer(BIG, BIG, BIG, b"", headers=[(b"content-type", media_type)])
    out, progress = _run(_scope(), sent)
    assert out == sent
    # Each chunk is out before the app makes the next one (a JSON stream's
    # start waits for the first chunk, which tells it is a stream).
    assert progress[1:] == [2, 3, 4, 5]


def test_a_websocket_is_not_looked_at():
    seen = []

    async def app(scope, receive, send):
        seen.append((receive, send))

    async def send(message):
        pass

    asyncio.run(RemoteJsonGzipMiddleware(app)(
        {"type": "websocket", "path": "/api/ws", "orbital.remote": True}, _receive, send))
    assert seen == [(_receive, send)]


# ── in the real app: order, and who counts as remote ────────────────────────

PHONE_ADDR = ("192.168.1.50", 50000)
MAC_ADDR = ("127.0.0.1", 50001)


@pytest.fixture
def real_app(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    from agent_os.api.app import create_app
    app = create_app(data_dir=str(tmp_path / "data"))
    monkeypatch.setattr(paired_phones, "machine_addresses", lambda: frozenset())

    async def big():
        return {"api_key": "sk-secret", "rows": json.loads(BIG)}
    app.add_api_route("/api/v2/_test/big", big)
    # Ahead of the routes that match any path.
    app.router.routes.insert(0, app.router.routes.pop())
    yield app
    paired_phones.configure(None)


def test_the_app_puts_it_around_the_redaction_and_inside_the_guard(real_app):
    order = [m.cls for m in real_app.user_middleware]   # outermost first
    assert (order.index(paired_phones.PairingGuard) < order.index(RemoteJsonGzipMiddleware)
            < order.index(RelayRedactionMiddleware))


def test_the_app_gzips_the_redacted_json_for_a_phone_only(real_app):
    from fastapi.testclient import TestClient
    store = paired_phones.get_store()
    _, cookie = store.redeem(store.issue_grant(), "iPhone")
    phone = TestClient(real_app, client=PHONE_ADDR)
    phone.cookies.set(paired_phones.COOKIE_NAME, cookie)
    headers = {"Accept-Encoding": "gzip"}

    r = phone.get("/api/v2/_test/big", headers=headers)
    assert r.status_code == 200
    assert r.headers["content-encoding"] == "gzip"
    assert "accept-encoding" in r.headers["vary"].lower()
    assert r.json() == {"api_key": "***", "rows": json.loads(BIG)}
    assert int(r.headers["content-length"]) < len(BIG) / 4

    r = TestClient(real_app, client=MAC_ADDR).get("/api/v2/_test/big", headers=headers)
    assert "content-encoding" not in r.headers
    assert r.json()["api_key"] == "sk-secret"


def test_the_app_closes_the_push_sender_when_it_stops(real_app):
    async def run():
        for hook in real_app.router.on_shutdown:
            if hook.__name__ == "_stop_phone_push":
                await hook()
    assert real_app.state.phone_push._closed is False
    asyncio.run(run())
    assert real_app.state.phone_push._closed is True
