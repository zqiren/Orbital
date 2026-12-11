# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The coarse region signal in the daily ping (spec 216).

Two values, both enums, so overseas and China installs can be told apart:

- ``ui_lang``: the interface language the app last reported (``zh`` | ``en``),
  ``None`` until it has reported one. Anything else stored becomes ``None``.
- ``tz_offset``: the machine's current UTC offset in whole hours, half-hour
  zones floored (India +5:30 → 5, Newfoundland −3:30 → −4), within −12…14;
  ``None`` when it cannot be read. Daylight saving moves it twice a year;
  that is expected and not corrected.

Nothing finer is collected: no IANA zone name, no city or country, and the
device's language list (``ui_languages``) never leaves the machine.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

EVENT = "environment"
UI_LANGS = ("zh", "en")
TZ_OFFSET_MIN = -12
TZ_OFFSET_MAX = 14


def ui_lang(value: object) -> str | None:
    return value if isinstance(value, str) and value in UI_LANGS else None


def tz_offset(value: object) -> int | None:
    """A whole-hour offset already in the enum, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if TZ_OFFSET_MIN <= value <= TZ_OFFSET_MAX else None


def tz_offset_hours(offset: timedelta | None) -> int | None:
    """A UTC offset as whole hours, floored, or ``None`` outside −12…14."""
    if offset is None:
        return None
    return tz_offset(math.floor(offset.total_seconds() / 3600))


def local_utc_offset() -> timedelta | None:
    try:
        return datetime.now().astimezone().utcoffset()
    except Exception:
        return None


def snapshot(ui_language: object, utc_offset: timedelta | None) -> dict:
    """The spool row's fields: only these two, already in their enums."""
    return {"ui_lang": ui_lang(ui_language), "tz_offset": tz_offset_hours(utc_offset)}
