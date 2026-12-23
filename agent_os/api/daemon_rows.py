# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A row the daemon itself sends through the inject route: its ``_meta``, and
the fact that it is not the user typing. Set in-process only; no request body
can claim it."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

_row_meta: ContextVar[dict | None] = ContextVar("orbital_daemon_row_meta", default=None)


@contextmanager
def row_meta(meta: dict):
    token = _row_meta.set(meta)
    try:
        yield
    finally:
        _row_meta.reset(token)


def current() -> dict | None:
    return _row_meta.get()
