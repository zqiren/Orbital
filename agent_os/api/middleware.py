# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Custom FastAPI middleware for the Agent OS daemon."""

import asyncio
import gzip
import json

from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response


class RelayRedactionMiddleware(BaseHTTPMiddleware):
    """Strip sensitive keys from JSON responses to anyone but this computer.

    When the caller is a paired phone, on Wi-Fi or through the anywhere
    address (``paired_phones.caller_is_remote``: the guard's classification
    and the in-process ``orbital.remote`` flag, never a header), any
    ``api_key`` field in the JSON response is replaced with ``"***"``. This
    keeps API keys off the phone.
    """

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)

        from agent_os.api.paired_phones import caller_is_remote
        if not caller_is_remote(request):
            return response

        content_type = response.headers.get("content-type", "")
        if "application/json" not in content_type:
            return response

        # Read the response body
        body_chunks = []
        async for chunk in response.body_iterator:
            if isinstance(chunk, bytes):
                body_chunks.append(chunk)
            else:
                body_chunks.append(chunk.encode("utf-8"))
        body_bytes = b"".join(body_chunks)

        try:
            data = json.loads(body_bytes)
        except (json.JSONDecodeError, ValueError):
            return Response(
                content=body_bytes,
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.media_type,
            )

        redacted = _redact(data)
        new_body = json.dumps(redacted)

        # Drop content-length so Starlette recalculates it for the new body
        new_headers = {
            k: v for k, v in response.headers.items()
            if k.lower() != "content-length"
        }

        return Response(
            content=new_body,
            status_code=response.status_code,
            headers=new_headers,
            media_type=response.media_type,
        )


#: Smaller bodies are not worth the header and the CPU.
GZIP_MIN_BYTES = 1024
#: Low: the answer is made per request, and JSON is already small at this level.
GZIP_LEVEL = 4
#: A response carrying one of these serves a file (``FileResponse``), not an
#: API answer: its length, ranges and validator describe the bytes as they are.
_FILE_HEADERS = ("content-disposition", "accept-ranges", "content-range", "etag")


class RemoteJsonGzipMiddleware:
    """gzip a large, complete JSON API answer to a phone.

    A phone downloads it through the relay, a byte tunnel that cannot
    compress. This computer's own requests are loopback and never touched
    (``paired_phones.caller_is_remote``, as in the redaction above).

    Only a 200 ``application/json`` answer under ``/api/`` whose body comes as
    one message is held back to be compressed. Everything else goes through
    message by message as it was sent, so a stream is never buffered.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if not _may_gzip_request(scope):
            return await self.app(scope, receive, send)

        held = None  # a response start waiting for its first body message

        async def send_maybe_gzipped(message):
            nonlocal held
            if message["type"] == "http.response.start" and _may_gzip_response(message):
                held = message
                return
            if held is not None:
                start, held = held, None
                body = message.get("body", b"")
                if (message["type"] == "http.response.body"
                        and not message.get("more_body", False)
                        and len(body) >= GZIP_MIN_BYTES):
                    # Off the loop: a long chat is megabytes.
                    body = await asyncio.to_thread(
                        gzip.compress, body, compresslevel=GZIP_LEVEL, mtime=0)
                    start = _gzipped_start(start, len(body))
                    message = {**message, "body": body}
                await send(start)
            await send(message)

        await self.app(scope, receive, send_maybe_gzipped)
        if held is not None:  # the app sent no body at all
            await send(held)


def _may_gzip_request(scope) -> bool:
    if (scope["type"] != "http" or scope.get("method") == "HEAD"
            or not scope.get("path", "").startswith("/api/")):
        return False
    from agent_os.api.paired_phones import caller_is_remote
    from agent_os.api.spa_static import accepts_gzip
    if not caller_is_remote(Request(scope)):
        return False
    headers = Headers(scope=scope)
    accepted = ",".join(headers.getlist("accept-encoding"))
    return "gzip" in accepted.lower() and accepts_gzip(accepted) and "range" not in headers


def _may_gzip_response(start) -> bool:
    headers = Headers(raw=list(start.get("headers") or []))
    media_type = headers.get("content-type", "").partition(";")[0].strip().lower()
    return (start["status"] == 200 and media_type == "application/json"
            and "content-encoding" not in headers
            and not any(name in headers for name in _FILE_HEADERS))


def _gzipped_start(start, length: int) -> dict:
    headers = MutableHeaders(raw=list(start.get("headers") or []))
    headers["Content-Encoding"] = "gzip"
    headers["Content-Length"] = str(length)
    vary = [v.strip() for line in headers.getlist("vary") for v in line.split(",") if v.strip()]
    if "*" not in vary and "accept-encoding" not in (v.lower() for v in vary):
        headers["Vary"] = ", ".join([*vary, "Accept-Encoding"])
    return {**start, "headers": headers.raw}


def _redact(obj):
    """Recursively strip api_key from dicts and lists."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "api_key":
                out[k] = "***"
            else:
                out[k] = _redact(v)
        return out
    if isinstance(obj, list):
        return [_redact(item) for item in obj]
    return obj
