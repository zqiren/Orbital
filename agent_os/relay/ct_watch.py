# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Watch the public certificate logs for this machine's own address.

Reading a sealed connection would need a certificate for this machine's
name from a public authority, and every such certificate is published in the
Certificate Transparency logs. This asks a log search (crt.sh by default) for
the name and reports any certificate whose serial this machine did not
request itself. A lookup that fails says nothing (it is retried later).
"""

from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)

DEFAULT_URL = "https://crt.sh/"


def _norm_serial(value: str) -> str:
    return (value or "").lower().replace(":", "").lstrip("0")


async def unknown_certificates(host: str, known_serials, base_url: str = DEFAULT_URL,
                               timeout: float = 30.0) -> list[dict] | None:
    """Certificates logged for exactly ``host`` that are not in
    ``known_serials``; None when the log search could not be read."""
    known = {_norm_serial(s) for s in known_serials}
    try:
        async with httpx.AsyncClient(timeout=timeout) as http:
            resp = await http.get(base_url, params={"q": host, "output": "json"},
                                  headers={"User-Agent": "Orbital certificate watch"})
        if resp.status_code != 200:
            return None
        rows = resp.json()
    except (httpx.HTTPError, ValueError):
        logger.debug("ct watch: log search unavailable", exc_info=True)
        return None
    if not isinstance(rows, list):
        return None
    out, seen = [], set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        names = {n.strip().lower() for n in str(row.get("name_value", "")).split("\n")}
        names.add(str(row.get("common_name", "")).strip().lower())
        if host not in names:
            continue
        serial = _norm_serial(str(row.get("serial_number", "")))
        if not serial or serial in known or serial in seen:
            continue
        seen.add(serial)
        out.append({"serial": serial, "issuer": str(row.get("issuer_name", ""))[:200],
                    "not_before": row.get("not_before"), "logged_at": row.get("entry_timestamp")})
    return out
