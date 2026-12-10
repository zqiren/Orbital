# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The models an ACP agent advertised in its last real session.

Cursor, Kimi Code and MiniMax Code advertise a ``model`` config option when a
session opens (``session/new`` / ``session/load`` / ``session/resume``) and
again in ``config_option_update`` notifications. Orbital opens those sessions
anyway, for the pinned or dispatched worker; this store keeps the list the
newest one reported, so the model picker can offer it. Orbital never starts
an agent or opens a session only to read the list: a throwaway session would
land in the agent's own history. Before an agent's first real session on this
install there is nothing here and the picker stays free text.

Keyed by agent slug and the binary's real path (a second copy or an update
that moves the binary reports its own list). One small JSON file in the
daemon's data dir, replaced atomically; the transport reports only when the
list differs from the stored one. dsh is not served from here: its list
depends on the rendered patch and is probed as before (``acp_models``).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from typing import Callable

from agent_os.agents.acp_models import effort_choices, model_choices

logger = logging.getLogger(__name__)

FILE_NAME = "acp-model-lists.json"
_FILE_VERSION = 1

# binary path -> slug of the acp-sdk agent Orbital resolved to that binary.
SlugResolver = Callable[[str], "str | None"]


def binary_key(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def options_from(config_options) -> dict | None:
    """``{"models", "efforts"}`` from a session's config options (dumped
    dicts, camelCase), or None when it advertises no model choices."""
    options = [o for o in config_options or [] if isinstance(o, dict)]
    models = model_choices(options)
    if not models:
        return None
    return {"models": models, "efforts": effort_choices(options)}


class ACPModelListStore:
    """``(slug, binary realpath) -> {"models", "efforts"}``, one JSON file."""

    def __init__(self, path: str | None, resolve_slug: SlugResolver | None = None):
        self._path = path
        self._resolve_slug = resolve_slug
        self._entries: dict[tuple[str, str], dict] = {}
        self._lock = threading.Lock()
        self._load()

    def get(self, slug: str, binary: str | None) -> dict | None:
        if not slug or not binary:
            return None
        with self._lock:
            hit = self._entries.get((slug, binary_key(binary)))
        return json.loads(json.dumps(hit)) if hit is not None else None

    def remember(self, binary: str, config_options, *, modes: list | None = None,
                 fresh_mode: str | None = None) -> bool:
        """Record what a real session advertised. A session without model
        choices or permission modes changes nothing. True when the stored
        list changed.

        ``modes`` (2026-12-09) is the agent's own permission-mode list
        (``[{id, name, hint?, risky?}]``) and ``fresh_mode`` the mode a FRESH
        session opened in before Orbital set one: the composer pill shows
        them before the agent's next session. Rows with modes but no models
        (Copilot advertises no model option) are skipped by an older build's
        reader, which requires models."""
        options = options_from(config_options) or {}
        if modes:
            options["modes"] = [dict(m) for m in modes if isinstance(m, dict) and m.get("id")]
        if not options or not binary:
            return False
        slug = None
        if self._resolve_slug is not None:
            try:
                slug = self._resolve_slug(binary)
            except Exception:  # noqa: BLE001 — display data
                logger.debug("acp model lists: slug lookup failed", exc_info=True)
        if not slug:
            return False
        key = (slug, binary_key(binary))
        with self._lock:
            previous = self._entries.get(key) or {}
            if fresh_mode:
                options["fresh_mode"] = fresh_mode
            elif "modes" in options and previous.get("fresh_mode"):
                options["fresh_mode"] = previous["fresh_mode"]
            if "models" not in options and previous.get("models"):
                options["models"] = previous["models"]
                options["efforts"] = previous.get("efforts") or []
            if self._entries.get(key) == options:
                return False
            self._entries[key] = options
            snapshot = dict(self._entries)
        self._write(snapshot)
        logger.info("acp model lists: %s now lists %d model(s), %d mode(s)", slug,
                    len(options.get("models") or []), len(options.get("modes") or []))
        return True

    def _load(self) -> None:
        if not self._path or not os.path.isfile(self._path):
            return
        try:
            with open(self._path, encoding="utf-8") as f:
                data = json.load(f)
            for row in data.get("entries") or []:
                slug, binary = row.get("slug"), row.get("binary")
                models, efforts = row.get("models") or [], row.get("efforts") or []
                modes = row.get("modes") or []
                if not (isinstance(slug, str) and isinstance(binary, str)
                        and isinstance(models, list) and isinstance(efforts, list)
                        and isinstance(modes, list) and (models or modes)):
                    continue
                entry: dict = {}
                if models:
                    entry["models"] = [m for m in models if isinstance(m, dict) and m.get("value")]
                    entry["efforts"] = [e for e in efforts if isinstance(e, dict) and e.get("value")]
                if modes:
                    entry["modes"] = [m for m in modes if isinstance(m, dict) and m.get("id")]
                if isinstance(row.get("fresh_mode"), str):
                    entry["fresh_mode"] = row["fresh_mode"]
                self._entries[(slug, binary)] = entry
        except Exception:  # noqa: BLE001 — a bad file is an empty store
            logger.warning("acp model lists: ignoring unreadable %s", self._path)

    def _write(self, entries: dict[tuple[str, str], dict]) -> None:
        if not self._path:
            return
        payload = {"version": _FILE_VERSION, "entries": [
            {"slug": s, "binary": b, **opts} for (s, b), opts in entries.items()]}
        try:
            directory = os.path.dirname(os.path.abspath(self._path))
            os.makedirs(directory, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".acp-model-lists-", suffix=".tmp",
                                       dir=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False)
                os.replace(tmp, self._path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except Exception:  # noqa: BLE001
            logger.warning("acp model lists: could not persist %s", self._path,
                           exc_info=True)


# ---------------------------------------------------------------------------
# Process-wide store: the transport's entry point
# ---------------------------------------------------------------------------

_store: ACPModelListStore | None = None


def install(store: ACPModelListStore | None) -> None:
    """Make ``store`` the daemon-wide store (settings wiring; tests reset it)."""
    global _store
    _store = store


def get_store() -> ACPModelListStore | None:
    return _store


def publish(binary: str | None, config_options, *, modes: list | None = None,
            fresh_mode: str | None = None) -> None:
    """A real session reported its config options. Never raises; a no-op
    with no store installed."""
    store = _store
    if store is None or not binary:
        return
    try:
        store.remember(binary, config_options, modes=modes, fresh_mode=fresh_mode)
    except Exception:  # noqa: BLE001
        logger.warning("acp model lists: publish failed", exc_info=True)


def lookup(slug: str, binary: str | None) -> dict | None:
    store = _store
    return store.get(slug, binary) if store is not None else None
