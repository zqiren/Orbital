# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Orbital started by the install command for the user's agent, and the
window's way to show a project the daemon names.

The user's agent runs ``curl -fsSL https://orbital.top/install.sh | sh -s --
--project .`` (or the PowerShell line). The agent must keep the screen while
it asks the user which projects to bring in, so the script starts Orbital
with its window held back:

* The script writes ``~/orbital/agent-setup.json`` (beside ``daemon.pid``)
  just before it starts the app, and only for a build that ships
  ``MARKER_NAME``. The desktop shell reads and deletes it at launch
  (:func:`take_hold`); a fresh one means: create the window hidden and do not
  bring the app forward (``main.open_window``). Anything wrong with the file
  (malformed, older than ``MAX_AGE_S``) and the app starts as before.
* The window comes forward when the daemon shows a project
  (:func:`show_project`, from ``POST /onboarding/agent-setup/import`` once
  the user answered, or ``/agent-setup`` when Orbital was already set up).
  A hidden window is first reloaded on that project (``?project=<id>``, the
  SPA's first route, web/src/utils/launchProject.ts), so the first page the
  user sees is the project, never the Welcome page it held behind.
* If the user opens Orbital themselves first (Dock, Cmd+Tab, Start Menu, the
  tray), the window shows as it is: the Welcome page, exactly as a launch
  without the script.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

HOLD_NAME = "agent-setup.json"
HOLD_VERSION = 1
# The script writes the file just before it opens the app; ten minutes
# covers a slow first launch. Older than that it is a leftover (the app never
# started), and a later launch by the user must not hide its window.
MAX_AGE_S = 600
# A clock that moved back a little between the write and the read.
_SKEW_S = 60

# The file whose presence in the bundle tells the install scripts that this
# build holds its window for them (macOS: Orbital.app/Contents/Resources/
# agent_os/desktop/; Windows: <install>\bin\_internal\agent_os\desktop\).
MARKER_NAME = "AGENT_SETUP"

EVENT = "orbital:open-project"

# How long a show waits for the window's first page (a cold launch: the
# daemon answers before the window exists), and for the reload on the
# project, before it shows anyway.
FIRST_LOAD_S = 30.0
RELOAD_S = 10.0


def hold_path() -> Path:
    """``~/orbital/agent-setup.json``: the folder of ``daemon.pid``, which
    both install scripts already know."""
    return Path.home() / "orbital" / HOLD_NAME


def take_hold(path: Path | None = None, *, now: float | None = None) -> bool:
    """Read the file once and delete it. True when it is a fresh request to
    start with the window held back; False for a missing, unreadable,
    malformed, stale or future-dated one (deleted in every case it existed,
    so it is acted on at most once)."""
    path = path or hold_path()
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return False
    except OSError:
        logger.warning("agent setup: could not read %s", path, exc_info=True)
        raw = None
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning("agent setup: could not delete %s", path, exc_info=True)
    if raw is None:
        return False
    try:
        # utf-8-sig: a BOM (some Windows writers add one) is not an error.
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError):
        logger.warning("agent setup: %s is not JSON; ignored", HOLD_NAME)
        return False
    if not isinstance(data, dict) or data.get("version") != HOLD_VERSION:
        logger.warning("agent setup: unknown format; ignored")
        return False
    created = data.get("created")
    if isinstance(created, bool) or not isinstance(created, (int, float)):
        logger.warning("agent setup: no time; ignored")
        return False
    age = (time.time() if now is None else now) - float(created)
    if age > MAX_AGE_S or age < -_SKEW_S:
        logger.info("agent setup: %.0f s old; ignored", age)
        return False
    return True


def launch_url(base_url: str, project_id: str | None) -> str:
    """``base_url`` plus ``project=<id>``, which the SPA turns into its
    first route (web/src/utils/launchProject.ts)."""
    if not project_id:
        return base_url
    parts = urllib.parse.urlsplit(base_url)
    query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    query.append(("project", project_id))
    return urllib.parse.urlunsplit(parts._replace(
        path=parts.path or "/", query=urllib.parse.urlencode(query)))


def open_project_js(project_id: str, session_id: str | None = None) -> str:
    """The script a shown window runs to switch the loaded SPA to a project
    (and one of its sessions)."""
    target = {"projectId": project_id}
    if session_id:
        target["sessionId"] = session_id
    detail = json.dumps(target)
    return f"window.dispatchEvent(new CustomEvent('{EVENT}', {{detail: {detail}}}))"


class Reveal:
    """Show a project in the desktop window (registered by the shell).

    Hidden (held for the agent, or closed by the user): reload it on the
    project, wait for that page, then show it, so nothing else is ever
    drawn in front of the user. Shown: switch the SPA in place and bring it
    forward. ``window`` is the pywebview window; the callables are the
    shell's (``is_hidden``/``mark_shown`` over its close state, ``activate``
    the platform's bring-to-front)."""

    def __init__(self, window, app_url: str, *, is_hidden: Callable[[], bool],
                 mark_shown: Callable[[], None], activate: Callable[[], None] = lambda: None,
                 first_load_s: float = FIRST_LOAD_S, reload_s: float = RELOAD_S):
        self._window = window
        self._app_url = app_url
        self._is_hidden = is_hidden
        self._mark_shown = mark_shown
        self._activate = activate
        self._first_load_s = first_load_s
        self._reload_s = reload_s
        self._loaded = threading.Event()
        self._ever_loaded = threading.Event()
        self._lock = threading.Lock()

    def on_loaded(self) -> None:
        """Bound to the window's ``loaded`` event."""
        self._ever_loaded.set()
        self._loaded.set()

    def __call__(self, project_id: str) -> None:
        with self._lock:
            # A cold launch: the daemon may answer before the window has its
            # first page; switching it before then would be lost.
            self._ever_loaded.wait(self._first_load_s)
            hidden = self._is_hidden()
            logger.info("agent setup: showing project %s (window %s)", project_id,
                        "hidden" if hidden else "shown")
            if hidden:
                self._loaded.clear()
                self._window.load_url(launch_url(self._app_url, project_id))
                if not self._loaded.wait(self._reload_s):
                    logger.warning("agent setup: the project page did not load in %.0f s; "
                                   "showing the window anyway", self._reload_s)
                self._mark_shown()
                self._window.show()
            else:
                self._window.evaluate_js(open_project_js(project_id))
                self._window.show()
            self._forward()

    def open_session(self, project_id: str, session_id: str | None) -> None:
        """A click on a system notification (``agent_os.desktop.notify``).
        Switched in place even when the window was closed: its page is live,
        and a reload would drop what the user was typing."""
        with self._lock:
            self._ever_loaded.wait(self._first_load_s)
            self._window.evaluate_js(open_project_js(project_id, session_id))
            self._mark_shown()
            self._window.show()
            self._forward()

    def _forward(self) -> None:
        try:
            self._activate()
        except Exception:
            logger.debug("agent setup: activate failed", exc_info=True)


# ---------------------------------------------------------------------------
# The window hook (set by the desktop shell; absent in a dev daemon)
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_show: Callable[[str], object] | None = None
_pending: str | None = None


def register_window(show: Callable[[str], object]) -> None:
    """The shell's way to show a project in its window. A project the daemon
    asked to show before the window existed (a cold launch where the answer
    came first) is shown now."""
    global _show, _pending
    with _lock:
        _show = show
        pending, _pending = _pending, None
    if pending:
        threading.Thread(target=_call, args=(show, pending), name="agent-setup-show",
                         daemon=True).start()


def clear_window() -> None:
    global _show, _pending
    with _lock:
        _show = None
        _pending = None


def _call(show: Callable[[str], object], project_id: str) -> bool:
    try:
        show(project_id)
        return True
    except Exception:
        logger.warning("agent setup: the window could not show %s", project_id, exc_info=True)
        return False


def show_project(project_id: str) -> bool:
    """Show ``project_id`` in the window. With no window yet it is kept and
    shown once the window registers (False now). Never raises."""
    global _pending
    with _lock:
        show = _show
        if show is None:
            _pending = project_id
            return False
    return _call(show, project_id)
