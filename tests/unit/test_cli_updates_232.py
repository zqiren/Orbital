# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 232: the update card's daemon side.

The CLI, npm and the workers' processes are stand-ins made in ``tmp_path``;
the send, the queue, the slots, the stop with its confirmed death, the setup
engine and the job runner are the real ones.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import psutil
import pytest

from agent_os.agents import cli_updates
from agent_os.agents.cli_updates import CliUpdates, Install, Offer, install_of
from agent_os.agents.manifest import AgentManifest, ManifestRuntime, ManifestSetup
from agent_os.agents.registry import AgentRegistry
from agent_os.agents.setup_engine import SetupEngine
from agent_os.api.routes import settings as settings_routes
from agent_os.daemon_v2.models import make_session_key
from agent_os.daemon_v2.sub_agent_manager import HeldUserRow, SubAgentManager
from agent_os.daemon_v2.worker_commands import WorkerCommandStore

posix_only = pytest.mark.skipif(os.name == "nt", reason="stub CLI is a shell script")
CODEX, CLAUDE = "@openai/codex", "@anthropic-ai/claude-code"


# ---------------------------------------------------------------------------
# Which install is it
# ---------------------------------------------------------------------------

def _file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    return path


def _link(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)
    return str(path)


@pytest.fixture
def home(tmp_path, monkeypatch):
    # Resolved: macOS's /var is a link, and the kinds are judged on real paths.
    root = tmp_path.resolve() / "home"
    root.mkdir()
    monkeypatch.setenv("HOME", str(root))
    # Windows takes "~" from USERPROFILE and ignores HOME.
    monkeypatch.setenv("USERPROFILE", str(root))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    return root


@posix_only
class TestInstallKind:
    def test_npm_behind_a_homebrew_style_link(self, home):
        brew = home / "opt" / "homebrew"
        real = _file(brew / "lib/node_modules" / CLAUDE / "bin/claude.exe")
        link = _link(brew / "bin/claude", real)
        assert install_of(link, CLAUDE, windows=False) == Install("npm", prefix=str(brew))

    def test_npm_under_nvm(self, home):
        node = home / ".nvm/versions/node/v22.1.0"
        link = _link(node / "bin/codex", _file(node / "lib/node_modules" / CODEX / "bin/codex.js"))
        assert install_of(link, CODEX, windows=False).prefix == str(node)

    def test_cask_gives_its_own_name(self, home):
        real = _file(home / "Caskroom/claude-code@latest/2.1.358/claude")
        assert install_of(_link(home / "bin/claude", real), CLAUDE, windows=False) \
            == Install("homebrew", cask="claude-code@latest")

    def test_claude_native(self, home):
        real = _file(home / ".local/share/claude/versions/2.1.354")
        assert install_of(_link(home / ".local/bin/claude", real), CLAUDE,
                          windows=False).kind == "native"

    def test_a_folder_this_user_cannot_write(self, home):
        prefix = home / "usr/local"
        link = _link(prefix / "bin/codex",
                     _file(prefix / "lib/node_modules" / CODEX / "bin/codex.js"))
        scope = prefix / "lib/node_modules/@openai"
        scope.chmod(0o555)
        try:
            assert install_of(link, CODEX, windows=False).writable is False
        finally:
            scope.chmod(0o755)

    @pytest.mark.parametrize("real", [
        "Library/pnpm/global/5/node_modules/@openai/codex/bin/codex.js",
        ".bun/install/global/node_modules/@openai/codex/bin/codex.js",
        "Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex",
        "somewhere/codex",
    ])
    def test_every_other_copy_is_not_ours(self, home, real):
        assert install_of(str(_file(home / real)), CODEX, windows=False) is None


def test_windows_kinds(home):
    prefix = home / "AppData/Roaming/npm"
    shim = _file(prefix / "codex.cmd")
    (prefix / "node_modules" / CODEX).mkdir(parents=True)
    assert install_of(str(shim), CODEX, windows=True) == Install("npm", prefix=str(prefix))
    native = _file(home / ".local/bin/claude.exe")
    assert install_of(str(native), CLAUDE, windows=True).kind == "native"
    winget = _file(home / "AppData/Local/Microsoft/WinGet/Links/claude.exe")
    assert install_of(str(winget), CLAUDE, windows=True) is None


# ---------------------------------------------------------------------------
# Channel and command
# ---------------------------------------------------------------------------

def test_the_users_claude_channel_and_the_managed_file_wins(tmp_path, monkeypatch):
    from agent_os.agents import permission_modes
    managed, user = tmp_path / "managed.json", tmp_path / "user.json"
    monkeypatch.setattr(permission_modes, "_claude_settings_files",
                        lambda _ws: [str(managed), str(user)])
    assert cli_updates.claude_channel() == "latest"
    user.write_text('{"autoUpdatesChannel": "stable"}')
    assert cli_updates.claude_channel() == "stable"
    managed.write_text('{"autoUpdatesChannel": "latest"}')
    assert cli_updates.claude_channel() == "latest"


@pytest.mark.parametrize("kind, answered", [("native", "url"), ("npm", "npm")])
def test_the_lookup_asks_for_the_users_channel(monkeypatch, kind, answered):
    asked = []

    async def fetch(url):
        asked.append(("url", url))
        return "2.1.352\n"

    async def view(npm, spec):
        asked.append(("npm", spec))
        return "2.1.352\n"
    monkeypatch.setattr(cli_updates, "claude_channel", lambda: "stable")
    monkeypatch.setattr(cli_updates, "fetch_text", fetch)
    monkeypatch.setattr(cli_updates, "npm_view", view)
    monkeypatch.setattr(cli_updates, "find_npm", lambda _b: "/n/npm")
    manifest = SimpleNamespace(slug="claude-code", setup=SimpleNamespace(npm_package=CLAUDE))
    assert asyncio.run(cli_updates.newest_version(
        manifest, Install(kind), "/x/claude")) == "2.1.352"
    assert asked == [(answered, f"{cli_updates.CLAUDE_RELEASES}/stable"
                      if kind == "native" else f"{CLAUDE}@stable")]


def test_a_prerelease_is_never_offered(monkeypatch):
    async def view(npm, spec):
        return "0.181.0-alpha.32"
    monkeypatch.setattr(cli_updates, "npm_view", view)
    monkeypatch.setattr(cli_updates, "find_npm", lambda _b: "/n/npm")
    manifest = SimpleNamespace(slug="codex", setup=SimpleNamespace(npm_package=CODEX))
    with pytest.raises(RuntimeError):
        asyncio.run(cli_updates.newest_version(manifest, Install("npm"), "/x/codex"))


def test_the_npm_command_names_the_prefix_the_version_and_claudes_script(monkeypatch):
    monkeypatch.setattr(cli_updates, "find_npm", lambda _b: "/n/npm")
    monkeypatch.setattr(cli_updates, "shell_line", lambda argv: argv)
    loaded = {}
    from agent_os.agents.manifest import ManifestLoader
    base = os.path.join(os.path.dirname(cli_updates.__file__), "manifests")
    for name in ("codex", "claude_code"):
        manifest = ManifestLoader.load(os.path.join(base, f"{name}.yaml"))
        loaded[name] = cli_updates.npm_install_command(
            manifest, "/p/bin/x", Install("npm", prefix="/p"), "1.2.3")
    assert loaded["codex"] == ["/n/npm", "install", "-g", "--prefix", "/p", f"{CODEX}@1.2.3"]
    assert loaded["claude_code"] == [
        "/n/npm", "install", "-g", "--prefix", "/p", f"--allow-scripts={CLAUDE}",
        f"{CLAUDE}@1.2.3"]


# ---------------------------------------------------------------------------
# The rig: a stub CLI and npm, real processes for workers
# ---------------------------------------------------------------------------

_CLI = """#!/bin/sh
[ "$1" = "--version" ] && {{ [ -f "{version}" ] && echo "codex-cli $(cat "{version}")" || exit 1; }}
exit 0
"""
_NPM = """#!/bin/sh
echo "$@" >> "{log}"
case "$1" in
  view) [ -f "{newest}" ] || exit 1; cat "{newest}"; exit 0;;
esac
while [ -f "{hold}" ]; do sleep 0.02; done
if [ -f "{fail}" ]; then
  echo "npm error code EACCES"
  [ "$(cat "{fail}")" = gone ] && rm -f "{version}"
  exit 243
fi
for last; do :; done
[ -f "{noop}" ] || echo "${{last##*@}}" > "{version}"
echo "changed 1 package"
"""


class _Procs:
    """The process manager's part the sends use."""
    background_work = None

    def __init__(self):
        self.stopped = []

    def set_turn_closed_callback(self, cb):
        self.turn_closed = cb

    def set_permission_request_callback(self, cb):
        pass

    def set_active_dispatch(self, *a, **k):
        pass

    def clear_dispatch(self, *a, **k):
        pass

    async def stop(self, project_id, handle, **k):
        self.stopped.append((project_id, handle))


class _Transport:
    can_fork_record = False

    def __init__(self, sent, key):
        self._popen = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        self._proc = psutil.Process(self._popen.pid)
        self._pending_approvals = {}
        self.background_agents = []
        self._sent, self._key = sent, key

    async def dispatch(self, message):
        self._sent.append((*self._key, message))


class _Adapter:
    def __init__(self, sent, key):
        self._transport = _Transport(sent, key)
        self.display_name, self.idle, self.alive = key[2], True, True

    def is_alive(self):
        return self.alive

    def is_idle(self):
        return self.idle

    async def stop(self):
        self.alive = False
        self._transport._proc.kill()
        self._transport._popen.wait()
        self._transport._proc = None


class _Lifecycle:
    def __init__(self):
        self.dropped = []

    async def on_queue_dropped(self, project_id, handle, *, dispatch_id=None, **k):
        self.dropped.append(dispatch_id)

    async def on_message_routed(self, *a, **k):
        pass


class _Manager(SubAgentManager):
    """Real except for the spawn itself, which registers a stand-in worker
    after a suspension, as the real start does."""
    STOP_CONFIRM_GRACE = 0.1
    spawn_gate: asyncio.Event | None = None

    async def _start_from_registry(self, project_id, handle, *, session_id, fresh=False, **k):
        if self.spawn_gate is not None:
            await self.spawn_gate.wait()
        await asyncio.sleep(0)
        if self.version_file is not None and not self.version_file.exists():
            return f"Error: {handle} is not installed"
        self.started.append((project_id, session_id, handle, fresh))
        adapter = _Adapter(self.sent, (project_id, session_id, handle))
        self._adapters.setdefault(make_session_key(project_id, session_id), {})[handle] = adapter
        return "Started"

    async def _dispatch_async(self, adapter, project_id, handle, payload, *,
                              session_id, dispatch_id=None):
        await adapter._transport.dispatch(payload)

    async def _build_recap(self, *a, **k):
        return ""


class Rig:
    def __init__(self, tmp_path, monkeypatch):
        self.prefix = tmp_path.resolve() / "prefix"
        self.version = tmp_path / "version"
        self.newest = tmp_path / "newest"
        self.hold = tmp_path / "hold"
        self.fail = tmp_path / "fail"
        self.noop = tmp_path / "noop"
        self.npm_log = tmp_path / "npm.log"
        self.version.write_text("0.175.0")
        self.newest.write_text("0.180.0")
        names = {k: str(getattr(self, k)) for k in ("version", "newest", "hold", "fail", "noop")}
        cli = _file(self.prefix / "lib/node_modules" / CODEX / "bin/codex.js")
        cli.write_text(_CLI.format(**names))
        npm = _file(self.prefix / "bin/npm")
        npm.write_text(_NPM.format(log=self.npm_log, **names))
        for path in (cli, npm):
            path.chmod(0o755)
        _link(self.prefix / "bin/stubcodex", cli)
        monkeypatch.setenv("PATH", f"{self.prefix / 'bin'}{os.pathsep}{os.environ['PATH']}")
        registry = AgentRegistry()
        registry.register(AgentManifest(
            manifest_version="1", name="Codex", slug="codex", description="", author="t",
            version="1", runtime=ManifestRuntime(adapter="cli", command="stubcodex",
                                                 transport="codex-appserver"),
            setup=ManifestSetup(check_command="stubcodex --version", npm_package=CODEX)))
        self.engine = SetupEngine(registry)
        self.lifecycle = _Lifecycle()
        self.sam = _Manager(_Procs(), registry=registry, setup_engine=self.engine,
                            lifecycle_observer=self.lifecycle)
        self.sam.sent, self.sam.started, self.sam.version_file = [], [], self.version
        self.events = []
        ws = SimpleNamespace(broadcast_global=self.events.append,
                             broadcast=lambda *a, **k: None)
        self.updates = CliUpdates(
            engine=self.engine, sub_agents=self.sam, broadcast=self.events.append,
            run_job=settings_routes._run_update_job,
            not_started=settings_routes._update_not_started, used_agents=lambda: {"codex"})
        for name, value in (("_setup_engine", self.engine), ("_ws_manager", ws),
                            ("_agent_updates", self.updates), ("_sub_agent_manager", self.sam)):
            monkeypatch.setattr(settings_routes, name, value)

    async def look(self):
        self.updates.look()
        await self.updates._look_task

    @property
    def row(self):
        rows = self.updates.rows()
        return rows[0] if rows else None

    @property
    def state(self):
        return self.row and self.row["state"]

    @property
    def installs(self):
        log = self.npm_log.read_text().splitlines() if self.npm_log.exists() else []
        return [line for line in log if line.startswith("install")]

    async def until(self, test, timeout=15.0):
        end = time.monotonic() + timeout
        while not test():
            assert time.monotonic() < end, "timed out"
            await asyncio.sleep(0.01)

    async def installing(self):
        """An install in progress, held at npm."""
        self.hold.write_text("")
        await self.look()
        self.updates.start(["codex"])
        await self.until(lambda: self.installs)

    def adapter(self, session="s", project="p"):
        return self.sam._adapters[make_session_key(project, session)]["codex"]

    async def end_turn(self, session="s"):
        self.adapter(session).idle = True
        await self.sam._on_prompt_turn_closed("p", "codex", session_id=session, cause="success")

    def close(self):
        for proc in psutil.Process().children(recursive=True):
            proc.kill()


@pytest.fixture
def rig(tmp_path, monkeypatch, home):
    settings_routes._login_jobs.clear()
    r = Rig(tmp_path, monkeypatch)
    yield r
    r.close()
    settings_routes._login_jobs.clear()


# ---------------------------------------------------------------------------
# Offers
# ---------------------------------------------------------------------------

@posix_only
@pytest.mark.asyncio
class TestOffer:
    async def test_a_newer_release_is_offered_and_starts_nothing(self, rig):
        await rig.look()
        assert rig.updates.rows() == [{
            "slug": "codex", "name": "Codex", "from": "0.175.0", "to": "0.180.0",
            "state": "idle", "kind": "auto"}]
        assert rig.installs == []

    async def test_an_agent_nobody_uses_is_not_looked_up(self, rig):
        rig.updates.used_agents = lambda: set()
        await rig.look()
        assert rig.row is None and not rig.npm_log.exists()

    async def test_a_failed_lookup_clears_the_offer(self, rig):
        await rig.look()
        rig.newest.unlink()
        await rig.look()
        assert rig.row is None

    async def test_a_lookup_that_hangs_ends_and_leaves_no_npm(self, rig, monkeypatch):
        await rig.look()
        monkeypatch.setattr(cli_updates, "LOOKUP_TIMEOUT_S", 0.3)
        (rig.prefix / "bin/npm").write_text("#!/bin/sh\nsleep 60\n")
        await rig.look()
        assert rig.row is None
        assert psutil.Process().children(recursive=True) == []

    async def test_a_newer_alpha_in_the_app_beside_an_older_npm_copy(self, rig):
        """Orbital drives the app's copy: not ours to update."""
        app = _file(rig.prefix / "ChatGPT.app/Contents/Resources/codex-cli/bin/codex")
        app.write_text("#!/bin/sh\necho codex-cli 0.181.0-alpha.3\n")
        app.chmod(0o755)
        rig.engine._resolved_paths["codex"] = str(app)
        await rig.look()
        assert rig.row is None

    async def test_the_copy_changing_after_the_look_withdraws_the_offer(self, rig):
        await rig.look()
        rig.engine._check_all_cache[0][0].binary_path = str(_file(rig.prefix / "elsewhere/codex"))
        assert rig.row is None

    async def test_a_homebrew_copy_is_a_manual_row(self, rig):
        real = _file(rig.prefix / "Caskroom/codex/0.175.0/codex")
        await rig.look()
        rig.engine._check_all_cache[0][0].binary_path = str(real)
        rig.updates._offers["codex"] = Offer(Install("homebrew", cask="codex"), "0.180.0")
        assert rig.row["kind"] == "manual"
        assert rig.row["command"] == "brew upgrade --cask codex"
        rig.updates.start(["codex"])
        assert rig.state == "idle"

    async def test_coming_back_looks_at_most_once_a_day(self, rig):
        looks = []
        rig.updates.look = lambda: looks.append(1)
        rig.updates.look_on_focus()
        rig.updates._last_look = time.time() - 3600
        rig.updates.look_on_focus()
        assert len(looks) == 1
        rig.updates._last_look = time.time() - 25 * 3600
        rig.updates.look_on_focus()
        assert len(looks) == 2


# ---------------------------------------------------------------------------
# Running one
# ---------------------------------------------------------------------------

@posix_only
@pytest.mark.asyncio
class TestRun:
    async def test_an_unused_agent_updates_at_once(self, rig):
        await rig.look()
        rig.updates.start(["codex"])
        await rig.until(lambda: rig.state == "done")
        assert rig.installs == [
            f"install -g --prefix {rig.prefix} {CODEX}@0.180.0"]
        assert rig.engine.cached_status("codex").version == "codex-cli 0.180.0"

    async def test_exit_zero_with_the_old_version_is_a_failure(self, rig):
        rig.noop.write_text("")
        await rig.look()
        rig.updates.start(["codex"])
        await rig.until(lambda: rig.state == "failed")
        assert rig.row["reason"] == "unverified"
        rig.noop.unlink()
        rig.updates.start(["codex"])
        await rig.until(lambda: rig.state == "done")

    async def test_both_buttons_are_one_job(self, rig):
        await rig.installing()
        answer = await settings_routes.trigger_sub_agent_update("codex")
        rig.updates.start(["codex"])
        assert answer["status"] == "running"
        rig.hold.unlink()
        await rig.until(lambda: rig.state == "done")
        assert len(rig.installs) == 1

    async def test_model_lists_are_forgotten(self, rig, monkeypatch):
        from agent_os.agent.transports import claude_models, codex_models
        cleared = []
        monkeypatch.setattr(codex_models, "clear_codex_models_cache", lambda: cleared.append("codex"))
        monkeypatch.setattr(claude_models, "clear_claude_models_cache", lambda: cleared.append("claude"))
        await rig.look()
        rig.updates.start(["codex"])
        await rig.until(lambda: rig.state == "done")
        assert sorted(cleared) == ["claude", "codex"]

    async def test_a_sweep_during_the_install_keeps_the_last_status(self, rig):
        await rig.installing()
        rig.version.unlink()        # npm has removed the old copy
        status = await asyncio.to_thread(rig.engine.check_agent, "codex")
        assert status.installed and status.version == "codex-cli 0.175.0"
        rig.hold.unlink()
        await rig.until(lambda: rig.state == "done")

    async def test_dismiss_forgets_a_failed_run_only(self, rig):
        rig.fail.write_text("")
        await rig.look()
        rig.updates.start(["codex"])
        await rig.until(lambda: rig.state == "failed")
        assert "EACCES" in rig.row["error"]
        rig.updates.dismiss()
        assert rig.state == "idle"

    async def test_a_failure_the_user_fixed_by_hand_goes_away(self, rig):
        rig.fail.write_text("gone")
        await rig.look()
        rig.updates.start(["codex"])
        await rig.until(lambda: rig.state == "failed")
        assert rig.row["command"] == f"npm install -g {CODEX}@latest"
        rig.version.write_text("0.180.0")
        await asyncio.to_thread(rig.engine.refresh_agent, "codex")
        assert rig.row is None


# ---------------------------------------------------------------------------
# When it may start
# ---------------------------------------------------------------------------

@posix_only
@pytest.mark.asyncio
class TestWaits:
    async def _waits(self, rig):
        if rig.row is None:
            await rig.look()
        rig.updates.start(["codex"])
        await rig.updates.sweep(0.0)
        await asyncio.sleep(0.05)
        return rig.state == "waiting" and rig.installs == []

    async def test_for_a_send_suspended_before_its_spawn(self, rig):
        await rig.look()
        rig.sam.spawn_gate = asyncio.Event()
        send = asyncio.create_task(rig.sam.send("p", "codex", "hi", session_id="s"))
        await asyncio.sleep(0)
        assert not rig.sam._adapters
        assert await self._waits(rig)
        rig.sam.spawn_gate.set()
        assert (await send).startswith("Message sent")
        assert rig.state == "waiting"

    @pytest.mark.parametrize("busy", ["turn", "queued", "approval", "background", "job"])
    async def test_for_a_busy_worker(self, rig, busy):
        await rig.sam.send("p", "codex", "hi", session_id="s")
        key = ("p", "s", "codex")
        adapter = rig.adapter()
        if busy == "queued":
            await rig.sam.send("p", "codex", "two", session_id="s")
        if busy != "turn":
            rig.sam._prompt_active.discard(key)
        if busy == "approval":
            adapter._transport._pending_approvals["r"] = asyncio.get_running_loop().create_future()
        if busy == "background":
            adapter._transport.background_agents = ["build"]
        if busy == "job":
            rig.sam._job_registry = SimpleNamespace(
                list_jobs=lambda pid, sid=None: [{"state": "running", "session_id": "s"}])
        assert await self._waits(rig)
        assert adapter.alive

    async def test_for_a_memory_record_on_a_fork(self, rig, monkeypatch):
        from agent_os.daemon_v2 import record_fork
        done = asyncio.Event()

        async def run_fork(*a, **k):
            await done.wait()
        monkeypatch.setattr(record_fork, "run_fork", run_fork)
        await rig.sam.send("p", "codex", "hi", session_id="s")
        rig.sam._prompt_active.clear()
        rig.adapter()._transport.can_fork_record = True
        record = asyncio.create_task(rig.sam.run_record_fork(
            "p", "s", "codex", "note", workspace="/w"))
        await asyncio.sleep(0)
        assert await self._waits(rig)
        assert rig.adapter().alive
        done.set()
        await record

    async def test_for_a_takeover_rebuild(self, rig):
        rig.sam._takeover_flights[("p", "s", "codex")] = asyncio.create_task(asyncio.sleep(60))
        assert await self._waits(rig)

    async def test_for_a_one_off_question_until_it_is_shut_down(self, rig, monkeypatch):
        from agent_os.agent.transports import codex_transport
        stopping, stopped = asyncio.Event(), asyncio.Event()

        class Once:
            def __init__(self, **k):
                pass

            async def start(self, *a):
                pass

            async def send(self, prompt):
                return "yes"

            async def stop(self):
                stopping.set()
                await stopped.wait()
        monkeypatch.setattr(codex_transport, "CodexTransport", Once)
        ask = asyncio.create_task(rig.sam.ask_once("codex", "q", cwd="/"))
        await asyncio.wait_for(stopping.wait(), 5)
        assert await self._waits(rig)
        stopped.set()
        assert await ask == "yes"
        await rig.until(lambda: rig.state == "done")

    async def test_the_sweep_stops_only_the_unused_worker_of_the_waiting_agent(self, rig):
        await rig.sam.send("p", "codex", "hi", session_id="s")
        await rig.end_turn()
        other = _Adapter([], ("p", "s", "claude-code"))
        rig.sam._adapters[make_session_key("p", "s")]["claude-code"] = other
        codex = rig.adapter()
        await rig.updates.sweep(0.0)
        assert codex.alive                       # nothing waits
        await rig.look()
        rig.updates.start(["codex"])
        await rig.updates.sweep(600)
        assert codex.alive and rig.state == "waiting"   # used just now
        rig.sam._last_worker_activity[make_session_key("p", "s")] -= 601
        await rig.updates.sweep(600)
        assert not codex.alive and other.alive
        await rig.until(lambda: rig.state == "done")


class _Stubborn(psutil.Process):
    """A process nothing can kill."""

    def terminate(self):
        pass

    def kill(self):
        pass


@posix_only
@pytest.mark.asyncio
class TestTeardown:
    async def _worker(self, rig):
        await rig.sam.send("p", "codex", "hi", session_id="s")
        await rig.end_turn()
        rig.sam._last_worker_activity.clear()
        return rig.adapter()

    async def test_an_unconfirmed_death_blocks_until_it_is_confirmed(self, rig):
        adapter = await self._worker(rig)
        real = adapter._transport._popen

        async def stop():                        # the transport only thinks so
            adapter.alive = False
            adapter._transport._proc = None
        adapter.stop = stop
        adapter._transport._proc = _Stubborn(real.pid)
        await rig.look()
        rig.updates.start(["codex"])
        await rig.updates.sweep(0.0)
        await rig.updates.sweep(0.0)
        await rig.until(lambda: rig.state == "failed")
        assert rig.row["reason"] == "could_not_stop"
        assert rig.events[-1]["type"] == "agent_updates.changed"
        assert any(e.get("reason") == "could_not_stop" for e in rig.events)
        # The slot goes, the process does not; Retry stays blocked, and a
        # second stop does not call it dead either.
        rig.sam.list_active("p", session_id="s")
        assert not rig.sam._adapters
        rig.updates.start(["codex"])
        await rig.updates.sweep(0.0)
        assert rig.state == "failed" and rig.installs == []
        real.kill()
        real.wait()
        rig.updates.start(["codex"])
        await rig.until(lambda: rig.state == "done")

    async def test_a_second_stop_does_not_confirm_what_the_first_could_not(self, rig):
        adapter = await self._worker(rig)
        real = adapter._transport._popen

        async def stop():
            adapter._transport._proc = None
        adapter.stop = stop
        adapter._transport._proc = _Stubborn(real.pid)
        assert "FAILED" in await rig.sam.stop("p", "codex", session_id="s")
        assert "FAILED" in await rig.sam.stop("p", "codex", session_id="s")
        assert rig.sam.begin_update("codex") is False
        real.kill()
        real.wait()
        assert rig.sam.begin_update("codex") is True and not rig.sam._adapters

    async def test_a_cleared_slot_does_not_hide_a_stop_in_progress(self, rig):
        adapter = await self._worker(rig)
        go = asyncio.Event()
        kill = adapter.stop

        async def slow():
            adapter.alive = False
            await go.wait()
            await kill()
        adapter.stop = slow
        await rig.look()
        stop = asyncio.create_task(rig.sam.stop("p", "codex", session_id="s"))
        await asyncio.sleep(0.05)
        rig.sam.list_active("p", session_id="s")
        assert not rig.sam._adapters
        rig.updates.start(["codex"])
        await asyncio.sleep(0.05)
        assert rig.state == "waiting" and rig.installs == []
        go.set()
        await stop
        await rig.until(lambda: rig.state == "done")

    async def test_a_message_during_the_stop_is_answered_not_refused(self, rig):
        adapter = await self._worker(rig)
        go = asyncio.Event()
        kill = adapter.stop

        async def slow():
            await go.wait()
            await kill()
        adapter.stop = slow
        stop = asyncio.create_task(rig.sam.stop("p", "codex", session_id="s"))
        await asyncio.sleep(0)
        send = asyncio.create_task(rig.sam.send("p", "codex", "again", session_id="s"))
        await asyncio.sleep(0.05)
        go.set()
        await stop
        assert (await send).startswith("Message sent")
        assert [m[3] for m in rig.sam.sent] == ["hi", "again"]


# ---------------------------------------------------------------------------
# Messages during an install
# ---------------------------------------------------------------------------

def _held(rows, text):
    async def persist(row):
        rows.append(row["content"])
    return HeldUserRow(row={"content": text, "nonce": text}, persist_fn=persist, text=text)


@posix_only
@pytest.mark.asyncio
class TestHeldMessages:
    async def test_each_goes_out_once_in_order(self, rig):
        await rig.installing()
        rows = []
        sam = rig.sam
        assert sam.holds_user_rows("p", "s", "codex")
        for text in ("one", "two"):
            answer = await sam.send("p", "codex", text, session_id="s", dispatch_id=text,
                                    initiator="user_pinned", held_row=_held(rows, text))
            assert answer.startswith("Message queued")
        assert [h["dispatch_id"] for h in sam.list_held_prompts("p")] == ["one", "two"]
        assert sam.list_active("p", session_id="s")[0]["status"] == "running"
        assert sam.list_active("p", session_id="s", published=True) == []
        assert rows == [] and not sam._adapters

        sam.spawn_gate = asyncio.Event()
        rig.hold.unlink()
        await rig.until(lambda: rig.state == "done")
        await rig.until(lambda: len(sam._prompt_queues.get(("p", "s", "codex"), ())) == 1)
        # "one" is on its way out; "three" must not pass "two".
        await sam.send("p", "codex", "three", session_id="s", dispatch_id="three",
                       initiator="user_pinned", held_row=_held(rows, "three"))
        sam.spawn_gate.set()
        await rig.until(lambda: sam.sent)
        await rig.end_turn()
        await rig.end_turn()
        await rig.end_turn()
        assert [m[3] for m in sam.sent] == ["one", "two", "three"] == rows
        assert len(sam.started) == 1
        assert (await sam.send("p", "codex", "four", session_id="s")).startswith("Message sent")

    async def test_send_now_stops_nothing(self, rig):
        await rig.installing()
        await rig.sam.send("p", "codex", "one", session_id="s", dispatch_id="one")
        assert await rig.sam.send_queued_now_outcome("p", "s", "one") == {
            "status": "refused", "sent": False, "queued": True, "reason": "updating"}

    async def test_a_deleted_message_is_not_sent(self, rig):
        await rig.installing()
        for text in ("one", "two"):
            await rig.sam.send("p", "codex", text, session_id="s", dispatch_id=text)
        assert await rig.sam.remove_queued_prompt("p", "s", "one") is True
        rig.hold.unlink()
        await rig.until(lambda: rig.sam.sent)
        assert [m[3] for m in rig.sam.sent] == ["two"]

    @pytest.mark.parametrize("delete_first", [True, False])
    async def test_delete_and_release_have_an_order(self, rig, delete_first):
        """Both wait for the lifecycle lock; whoever gets it first wins, and
        the message is either sent once or never."""
        sam = rig.sam
        assert sam.begin_update("codex")
        await sam.send("p", "codex", "one", session_id="s", dispatch_id="one")
        lock = sam._get_lock("p", session_id="s")
        await lock.acquire()
        if delete_first:
            delete = asyncio.create_task(sam.remove_queued_prompt("p", "s", "one"))
            await asyncio.sleep(0)
            sam.end_update("codex")
        else:
            sam.end_update("codex")
            await asyncio.sleep(0)
            delete = asyncio.create_task(sam.remove_queued_prompt("p", "s", "one"))
        await asyncio.sleep(0)
        lock.release()
        assert await delete is delete_first
        await rig.until(lambda: not sam._gate.releasing)
        assert len(sam.sent) == (0 if delete_first else 1)
        assert (await sam.send("p", "codex", "next", session_id="s")).startswith(
            "Message sent" if delete_first else "Message queued")

    async def test_a_failed_install_still_releases_them(self, rig):
        rig.fail.write_text("")
        await rig.installing()
        await rig.sam.send("p", "codex", "one", session_id="s")
        rig.hold.unlink()
        await rig.until(lambda: rig.state == "failed")
        await rig.until(lambda: rig.sam.sent)
        assert rig.lifecycle.dropped == []

    async def test_when_the_cli_is_gone_every_one_is_marked_not_sent(self, rig):
        rig.fail.write_text("gone")
        await rig.installing()
        rows = []
        for text in ("one", "two"):
            await rig.sam.send("p", "codex", text, session_id="s", dispatch_id=text,
                               held_row=_held(rows, text))
        rig.hold.unlink()
        await rig.until(lambda: len(rig.lifecycle.dropped) == 2)
        assert rig.lifecycle.dropped == ["one", "two"] == rows
        assert rig.sam.sent == [] and not rig.sam._gate.releasing
        assert rig.row["reason"] == "cli_missing_after_update"

    async def test_a_message_that_resets_the_thread_still_does(self, rig):
        await rig.installing()
        await rig.sam.send("p", "codex", "new", session_id="s", fresh=True)
        rig.hold.unlink()
        await rig.until(lambda: rig.sam.sent)
        assert rig.sam.started == [("p", "s", "codex", True)]

    async def test_stopping_the_session_drops_them(self, rig):
        await rig.installing()
        await rig.sam.send("p", "codex", "one", session_id="s", dispatch_id="one")
        await rig.sam.stop_all("p", session_id="s")
        rig.hold.unlink()
        await rig.until(lambda: rig.state == "done")
        assert rig.sam.sent == [] and rig.lifecycle.dropped == ["one"]

    async def test_no_other_start_of_the_agent(self, rig, tmp_path):
        await rig.installing()
        assert rig.sam.can_ask_once("codex") is False
        with pytest.raises(RuntimeError, match="being updated"):
            await rig.sam.ask_once("codex", "q", cwd="/")
        store = WorkerCommandStore(None)
        ask = lambda: rig.sam.probe_worker_commands("codex", str(tmp_path))  # noqa: E731
        assert await store.commands_for("codex", str(tmp_path), ask) == []
        assert store._failed_at == {}      # asked again at the next opening
