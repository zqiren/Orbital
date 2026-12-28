# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Newer versions of the agent CLIs the user works with, and the one list of
update jobs (spec 232).

* **What is offered.** Only the copy Orbital drives, only for agents in
  ``CARD_AGENTS`` the user has used lately, and only when that copy is of a
  kind Orbital can update (npm, Claude Code's native installer) or can name
  the command for (Homebrew). Stable releases only, on the user's own Claude
  channel. A lookup that fails means no offer.
* **When it looks.** On events (app start, the agents settings page, Refresh,
  the user coming back to the window), never on a timer.
* **Updating.** The update card and the Settings button share the jobs here. A
  job waits until ``SubAgentManager.begin_update`` says Orbital has no process
  of the agent, then runs through the login-job runner. One install at a time:
  two global npm installs into one folder can collide.

Newest versions and jobs live in memory; a restart looks again.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Iterable
from uuid import uuid4

from agent_os.agent.transports.process_kill import kill_spawned_tree
from agent_os.agents.setup_engine import release_key
from agent_os.utils.subprocess_flags import win_no_window_flags

logger = logging.getLogger(__name__)

#: The agents in the update card. Each is added after a real update and a real
#: turn on the new version (other manifests name an ``npm_package`` too).
CARD_AGENTS = ("claude-code", "codex")
#: "Agents the user uses": pinned in a session active this recently.
USED_WITHIN_S = 30 * 24 * 3600
#: Coming back to the window looks for versions at most this often.
FOCUS_LOOK_INTERVAL_S = 24 * 3600
LOOKUP_TIMEOUT_S = 10.0

CLAUDE_RELEASES = "https://downloads.claude.ai/claude-code-releases"
HOMEBREW_CASKS = "https://formulae.brew.sh/api/cask"

WAITING, RUNNING, DONE, FAILED = "waiting", "running", "done", "failed"
COULD_NOT_STOP = "could_not_stop"

_VERSION_RE = re.compile(r"\d+\.\d+(?:\.\d+)?(?:-[0-9A-Za-z.-]+)?")


def version_of(text: str | None) -> str | None:
    """The version in a ``--version`` line or a feed's answer."""
    match = _VERSION_RE.search(text or "")
    return match.group(0) if match else None


# ---------------------------------------------------------------------------
# Which install is it
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Install:
    kind: str                # "npm" | "native" | "homebrew"
    prefix: str = ""         # npm: the global prefix that holds this copy
    writable: bool = True    # npm: this user can replace it
    cask: str = ""           # homebrew


def install_of(binary: str | None, npm_package: str | None, *,
               windows: bool = os.name == "nt") -> Install | None:
    """How the copy at ``binary`` was installed, from its REAL path (npm's
    ``/opt/homebrew/bin/claude`` is a link into ``lib/node_modules``). None
    for every kind Orbital does not know how to update."""
    if not binary:
        return None
    real = os.path.realpath(binary)
    path = real.replace("\\", "/")
    cask = re.search(r"/Caskroom/([^/]+)/", path)
    if cask:
        return Install("homebrew", cask=cask.group(1))
    if npm_package:
        if windows:
            prefix = os.path.dirname(real)
            package = os.path.join(prefix, "node_modules", *npm_package.split("/"))
            found = real.lower().endswith(".cmd") and os.path.isdir(package)
            touched = [os.path.dirname(package), prefix]
        else:
            prefix, found, _rest = path.partition(f"/lib/node_modules/{npm_package}/")
            package = f"{prefix}/lib/node_modules/{npm_package}"
            touched = [os.path.dirname(package), f"{prefix}/bin"]
        if found:
            return Install("npm", prefix=prefix,
                           writable=all(os.access(d, os.W_OK) for d in touched))
    home = os.path.expanduser("~")
    if windows:
        native = os.path.normcase(os.path.abspath(binary)) == os.path.normcase(
            os.path.join(home, ".local", "bin", "claude.exe"))
    else:
        native = path.startswith(
            os.path.realpath(home) + "/.local/share/claude/versions/")
    return Install("native") if native else None


def claude_channel() -> str:
    """The release channel ``claude update`` follows: ``autoUpdatesChannel``
    in the company-managed settings, then the user's."""
    from agent_os.agents.permission_modes import _claude_settings_files
    for path in _claude_settings_files(None):
        try:
            with open(path, encoding="utf-8") as f:
                channel = json.load(f).get("autoUpdatesChannel")
        except (OSError, ValueError, AttributeError):
            continue
        if channel in ("latest", "stable"):
            return channel
    return "latest"


def release_channel(slug: str) -> str:
    return claude_channel() if slug == "claude-code" else "latest"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def find_npm(binary: str | None) -> str | None:
    """The npm to update an npm-method install with: the one next to the CLI
    first (an nvm / fnm layout keeps ``bin/claude`` beside ``bin/npm``, and
    PATH's npm may belong to another node), then PATH. ``shutil.which``
    applies PATHEXT, so Windows gets ``npm.cmd``."""
    names = ("npm.cmd", "npm.exe", "npm") if os.name == "nt" else ("npm",)
    if binary:
        directory = os.path.dirname(binary)
        for name in names:
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate):
                return candidate
    return shutil.which("npm")


def shell_line(argv: list[str]) -> str:
    """``argv`` quoted for the shell the jobs run through."""
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def npm_install_command(manifest, binary: str, install: Install, wanted: str) -> str | None:
    """Replace exactly the copy Orbital found (``--prefix``) with ``wanted``
    (a version, or a channel tag). None when npm is not found."""
    npm = find_npm(binary)
    if npm is None:
        return None
    package = manifest.setup.npm_package
    argv = [npm, "install", "-g", "--prefix", install.prefix]
    if manifest.setup.npm_install_scripts:
        # npm 12 skips install scripts unless told otherwise, and this
        # package puts its program in place with one.
        argv.append(f"--allow-scripts={package}")
    return shell_line([*argv, f"{package}@{wanted}"])


# ---------------------------------------------------------------------------
# Newest version
# ---------------------------------------------------------------------------

async def fetch_text(url: str) -> str:
    import httpx
    async with httpx.AsyncClient(timeout=LOOKUP_TIMEOUT_S, follow_redirects=True) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.text


async def npm_view(npm: str, spec: str) -> str:
    """``npm view <spec> version``: npm, not the registry directly, so the
    registry and proxy the user set for npm answer, the ones the install will
    use."""
    proc = await asyncio.create_subprocess_shell(
        shell_line([npm, "view", spec, "version"]),
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, creationflags=win_no_window_flags())
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), LOOKUP_TIMEOUT_S)
    finally:
        await kill_spawned_tree(proc, label="npm view")
    if proc.returncode:
        raise RuntimeError(f"npm view exited {proc.returncode}")
    return out.decode("utf-8", errors="replace")


async def newest_version(manifest, install: Install, binary: str) -> str:
    """The newest stable release for this install. Raises when there is no
    usable answer."""
    channel = await asyncio.to_thread(release_channel, manifest.slug)
    if install.kind == "homebrew":
        text = str(json.loads(await fetch_text(
            f"{HOMEBREW_CASKS}/{install.cask}.json"))["version"])
    elif install.kind == "npm":
        npm = find_npm(binary)
        if npm is None:
            raise RuntimeError("npm not found")
        text = await npm_view(npm, f"{manifest.setup.npm_package}@{channel}")
    else:
        text = await fetch_text(f"{CLAUDE_RELEASES}/{channel}")
    version = version_of(text)
    if version is None or "-" in version:
        raise RuntimeError(f"no stable version in {text.strip()[:80]!r}")
    return version


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Offer:
    install: Install
    version: str


@dataclass
class Job:
    slug: str
    name: str
    command: str
    from_version: str | None = None
    #: What the CLI must be at afterwards. None for a Settings update of an
    #: install the card does not list: only the version floor counts.
    target: str | None = None
    state: str = WAITING
    job_id: str = field(default_factory=lambda: uuid4().hex[:12])
    error: str = ""
    reason: str | None = None
    manual_command: str | None = None


class CliUpdates:
    """``run_job(job)`` runs the command and answers with its login-job entry;
    ``not_started(job)`` announces a job that failed before it could run."""

    def __init__(self, *, engine, sub_agents, broadcast: Callable[[dict], None],
                 run_job: Callable[[Job], Awaitable[dict]],
                 not_started: Callable[[Job], None],
                 used_agents: Callable[[], Iterable[str]] = lambda: ()) -> None:
        self._engine = engine
        self._sam = sub_agents
        self._broadcast = broadcast
        self._run_job = run_job
        self._not_started = not_started
        self.used_agents = used_agents
        self._offers: dict[str, Offer] = {}
        self._jobs: dict[str, Job] = {}
        self._look_task: asyncio.Task | None = None
        self._last_look: float | None = None   # wall clock: a Mac sleeps
        self._tasks: set[asyncio.Task] = set()
        gate = getattr(sub_agents, "_gate", None)
        if gate is not None:
            gate.on_free = self.pump

    # -- looking -------------------------------------------------------------

    def look(self) -> None:
        """Look for newer versions in the background, once at a time."""
        if self._look_task is not None and not self._look_task.done():
            return
        self._last_look = time.time()
        self._look_task = asyncio.get_running_loop().create_task(self._look())

    def look_on_focus(self) -> None:
        if self._last_look is None or time.time() - self._last_look >= FOCUS_LOOK_INTERVAL_S:
            self.look()

    async def _look(self) -> None:
        """Each look replaces the last answers; a failed one leaves none."""
        try:
            statuses = await asyncio.to_thread(self._engine.settled_statuses)
            used = set(await asyncio.to_thread(self.used_agents))
        except Exception:
            logger.warning("agent updates: could not list the agents in use", exc_info=True)
            statuses, used = [], set()
        wanted = [s for s in statuses if s.slug in CARD_AGENTS and s.slug in used]
        found = await asyncio.gather(*(self._find_offer(s) for s in wanted))
        self._offers = {s.slug: offer for s, offer in zip(wanted, found) if offer}
        self._changed()

    async def _find_offer(self, status) -> Offer | None:
        manifest = self._engine._registry.get(status.slug)
        install = await asyncio.to_thread(self._install_of, manifest, status)
        if install is None:
            return None
        if not install.writable:
            logger.info("agent updates: %s is in a folder this user cannot write (%s); "
                        "not offered", status.slug, install.prefix)
            return None
        try:
            return Offer(install, await newest_version(
                manifest, install, status.binary_path))
        except Exception as exc:  # noqa: BLE001 — no answer, no offer
            logger.info("agent updates: no newest version for %s (%s: %s)",
                        status.slug, type(exc).__name__, exc)
            return None

    @staticmethod
    def _install_of(manifest, status) -> Install | None:
        if not status.installed or manifest is None:
            return None
        return install_of(status.binary_path, manifest.setup.npm_package)

    def _current_offer(self, slug: str):
        """``(status, offer)`` while the last look still applies: the same
        install as then, and older than what was found."""
        offer = self._offers.get(slug)
        status = self._status(slug)
        if offer is None or status is None:
            return None
        if self._install_of(self._engine._registry.get(slug), status) != offer.install:
            return None
        now = release_key(status.version)
        if now is None or release_key(offer.version) <= now:
            return None
        return status, offer

    def _status(self, slug: str):
        for status in self._engine.check_all_cached() or []:
            if status.slug == slug:
                return status
        return None

    # -- what the card shows ---------------------------------------------------

    def rows(self) -> list[dict]:
        out = []
        for slug in CARD_AGENTS:
            job = self._jobs.get(slug)
            current = self._current_offer(slug)
            if job is not None and job.target and not self._settled(job, current):
                out.append(self._job_row(job))
            elif current is not None:
                status, offer = current
                row = {"slug": slug, "name": status.name, "from": version_of(status.version),
                       "to": offer.version, "state": "idle", "kind": "auto"}
                if offer.install.kind == "homebrew":
                    row.update(kind="manual",
                               command=f"brew upgrade --cask {offer.install.cask}")
                out.append(row)
        return out

    def _settled(self, job: Job, current) -> bool:
        """A finished job the installed version has overtaken: a newer release
        is out, or the user fixed a failed one by hand."""
        if job.state == DONE:
            return current is not None
        if job.state == FAILED:
            status = self._status(job.slug)
            now = release_key(status.version) if status is not None else None
            return now is not None and now >= release_key(job.target)
        return False

    @staticmethod
    def _job_row(job: Job) -> dict:
        row = {"slug": job.slug, "name": job.name, "from": job.from_version,
               "to": job.target, "state": job.state, "kind": "auto"}
        if job.state == FAILED:
            row.update(error=job.error, reason=job.reason)
            if job.manual_command:
                row["command"] = job.manual_command
        return row

    @property
    def installing(self) -> bool:
        return any(j.state == RUNNING for j in self._jobs.values())

    # -- starting ----------------------------------------------------------------

    def start(self, slugs: Iterable[str]) -> None:
        """Update the offered agents among ``slugs``, and retry failed ones
        with the command they were started with (it works without the CLI)."""
        self._begin_run()
        for slug in slugs:
            job = self._jobs.get(slug)
            if job is not None and job.state == FAILED:
                self._retry(job)
                continue
            current = self._current_offer(slug)
            if current is None or self._active(job):
                continue
            status, offer = current
            manifest = self._engine._registry.get(slug)
            command = self.command_for(manifest, status.binary_path, offer.install,
                                       offer.version)
            if command:
                self._jobs[slug] = Job(slug, status.name, command,
                                       from_version=version_of(status.version),
                                       target=offer.version)
        self._changed()
        self.pump()

    def start_from_settings(self, slug: str, name: str, command: str) -> Job:
        """The Settings button: the same job as the card's when the agent has
        an offer or a job already, else ``command`` with the floor check."""
        if not self._active(self._jobs.get(slug)):
            self.start([slug])
        job = self._jobs.get(slug)
        if job is None or job.state == DONE:
            job = self._jobs[slug] = Job(slug, name, command)
            self._changed()
            self.pump()
        return job

    def command_for(self, manifest, binary: str, install: Install | None,
                    wanted: str) -> str | None:
        """The command that updates this copy; None when Orbital has none."""
        if install is not None and install.kind == "npm":
            return npm_install_command(manifest, binary, install, wanted)
        if install is not None and install.kind == "native" and manifest.setup.update_command:
            return self._engine._substitute_binary(
                manifest.setup.update_command, manifest.runtime.command, binary)
        return None

    def dismiss(self) -> None:
        """The user closed a finished or failed run."""
        self._jobs = {s: j for s, j in self._jobs.items() if self._active(j)}
        self._changed()

    @staticmethod
    def _active(job: Job | None) -> bool:
        return job is not None and job.state in (WAITING, RUNNING)

    def _begin_run(self) -> None:
        """A new run forgets the finished one; a retry belongs to its run."""
        if all(j.state == DONE for j in self._jobs.values()):
            self._jobs = {}

    @staticmethod
    def _retry(job: Job) -> None:
        job.state, job.job_id = WAITING, uuid4().hex[:12]
        job.error, job.reason, job.manual_command = "", None, None

    # -- running ---------------------------------------------------------------

    def pump(self) -> None:
        """Start the first waiting job whose agent is free, unless an install
        runs. Called at every event that can free one."""
        if self.installing:
            return
        for job in list(self._jobs.values()):
            if job.state != WAITING:
                continue
            if self._sam is None or self._sam.begin_update(job.slug):
                job.state = RUNNING
                task = asyncio.get_running_loop().create_task(self._install(job))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
                self._changed()
                return
            if self._sam.stuck_after_stop(job.slug):
                job.state, job.reason = FAILED, COULD_NOT_STOP
                logger.warning("agent updates: %s could not be stopped; not updated", job.slug)
                self._not_started(job)
                self._changed()

    async def sweep(self, unused_s: float) -> None:
        """One step of the idle sweep: stop the unused workers of the agents
        whose update waits, then look whether one can start."""
        for job in list(self._jobs.values()):
            if job.state == WAITING and self._sam is not None:
                await self._sam.stop_unused_workers(job.slug, unused_s)
        self.pump()

    async def _install(self, job: Job) -> None:
        try:
            try:
                entry = await self._run_job(job)
            except Exception as exc:  # noqa: BLE001 — shown on the row
                logger.exception("agent updates: updating %s raised", job.slug)
                entry = {"status": "failed", "tail": [str(exc)]}
            if entry.get("status") == "complete":
                job.state = DONE
            else:
                job.state, job.reason = FAILED, entry.get("reason")
                job.manual_command = entry.get("manual_command")
                job.error = "\n".join(entry.get("tail") or []) or (
                    f"exit code {entry.get('return_code')}")
        finally:
            if self._sam is not None:
                self._sam.end_update(job.slug)
        self._changed()
        self.pump()

    def _changed(self) -> None:
        self._broadcast({"type": "agent_updates.changed"})
