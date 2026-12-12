# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""How the app's own static files are served (spec 211).

A phone on the anywhere address loads the desktop's own build through the
relay, so the bytes matter: the main bundle is 1.73 MB raw and 0.53 MB
gzipped, and a hashed file under ``/assets/`` never changes. So:

- ``/assets/*``: ``Cache-Control: public, max-age=31536000, immutable``;
- everything else (``index.html``, ``sw.js``, icons, the manifest):
  ``no-cache`` (revalidate, so an upgrade is seen at once);
- text-like files over 1 KB are gzipped when the browser accepts gzip
  (compressed once per file version and kept in memory).

``index_html`` injects the page flags: ``__AGENT_OS_LOCAL__`` (always),
``__ORBITAL_REMOTE__`` for a caller that is not this computer, and
``__ORBITAL_ANYWHERE__`` when the page came through the anywhere address.
"""

from __future__ import annotations

import asyncio
import gzip
import mimetypes
import os
import threading

from starlette.responses import FileResponse, HTMLResponse, Response

IMMUTABLE = "public, max-age=31536000, immutable"
REVALIDATE = "no-cache"
_COMPRESSIBLE = frozenset({".js", ".mjs", ".css", ".html", ".svg", ".json", ".map", ".txt",
                           ".wasm", ".xml", ".webmanifest", ".ico", ".ttf", ".otf"})
_MIN_GZIP = 1024
_CACHE_LIMIT = 96 * 1024 * 1024

_gz_cache: dict[tuple, bytes] = {}
_gz_bytes = 0
_gz_lock = threading.Lock()


def accepts_gzip(header: str | None) -> bool:
    for part in (header or "").split(","):
        name, _, params = part.strip().partition(";")
        if name.strip().lower() in ("gzip", "*"):
            q = params.strip().lower()
            if q.startswith("q="):
                try:
                    return float(q[2:]) > 0
                except ValueError:
                    return False
            return True
    return False


def _gzipped(path: str, stat: os.stat_result) -> bytes:
    global _gz_bytes
    key = (path, stat.st_mtime_ns, stat.st_size)
    with _gz_lock:
        hit = _gz_cache.get(key)
    if hit is not None:
        return hit
    with open(path, "rb") as f:
        data = gzip.compress(f.read(), compresslevel=6, mtime=0)
    with _gz_lock:
        if _gz_bytes + len(data) > _CACHE_LIMIT:
            _gz_cache.clear()
            _gz_bytes = 0
        _gz_cache[key] = data
        _gz_bytes += len(data)
    return data


async def file_response(request, file_path: str, rel_path: str):
    rel = rel_path.replace("\\", "/").lstrip("/")
    cache = IMMUTABLE if rel.startswith("assets/") else REVALIDATE
    ext = os.path.splitext(file_path)[1].lower()
    stat = os.stat(file_path)
    if ext in _COMPRESSIBLE and stat.st_size >= _MIN_GZIP and accepts_gzip(request.headers.get("accept-encoding")):
        data = await asyncio.to_thread(_gzipped, file_path, stat)
        media = mimetypes.guess_type(file_path)[0] or "application/octet-stream"
        if media.startswith("text/") or media in ("application/javascript", "image/svg+xml", "application/json"):
            media += "; charset=utf-8" if "charset" not in media else ""
        return Response(data, media_type=media, headers={
            "Content-Encoding": "gzip", "Vary": "Accept-Encoding", "Cache-Control": cache,
            "ETag": f'"{stat.st_mtime_ns:x}-{stat.st_size:x}-gz"'})
    return FileResponse(file_path, stat_result=stat, headers={"Cache-Control": cache, "Vary": "Accept-Encoding"})


def page_flags(caller) -> str:
    flags = "window.__AGENT_OS_LOCAL__=true;"
    if caller is not None and not caller.is_computer:
        flags += "window.__ORBITAL_REMOTE__=true;"
        if caller.relayed:
            flags += "window.__ORBITAL_ANYWHERE__=true;"
    return flags


def index_html(raw: str, caller) -> HTMLResponse:
    html = raw.replace("<head>", f"<head><script>{page_flags(caller)}</script>", 1)
    return HTMLResponse(html, headers={"Cache-Control": REVALIDATE})
