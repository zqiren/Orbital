"""Top-level test fixtures.

Autouse: patches ``agent_os.api.app.acquire_pid_file`` so tests that call
``create_app()`` don't fail with ``DaemonAlreadyRunning`` when a real Orbital
daemon happens to be running on the dev machine. Tests that intentionally
exercise the PID-file behaviour (``test_session_file_locking.py``) import
``acquire_pid_file`` directly from ``agent_os.utils.pid_file`` and are
unaffected by patching the re-export in ``agent_os.api.app``.

Also enforces the resource markers declared in pyproject.toml: marked tests
are skipped by default unless the resource is present or explicitly opted
into via env var. See docs/TESTING-markers.md for the run commands.

Autouse: patches ``agent_os.api.app.schedule_sandbox_grant_refresh`` so a
test that enters the ``create_app()`` lifespan (``with TestClient(...)``) on a
Windows machine where the ``AgentOS-Worker`` account exists does not run the
REAL spec 109 startup refresh — ``icacls /grant`` on the developer's own
``%LOCALAPPDATA%\\Programs``, npm, uv ... roots, a ~20 s subtree walk per root
in a background thread. ``test_startup_sandbox_grant_refresh.py`` imports the
function directly and is unaffected.

Session-scoped autouse: sets ``AGENT_OS_TELEMETRY_DISABLED`` so no test
process posts a ping to the production telemetry endpoint (spec 063 §2 — test
runs produced ~98% of the stored install fleet).

No test may run an agent CLI installed on this machine: see
``tests/agent_cli_guard.py``, installed below for everything under ``tests/``.
Tests of the real app also get an empty home folder (``own_home``).
"""

import functools
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tests import agent_cli_guard

agent_cli_guard.install()  # at import: collection is covered too

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _opted_in(env_var: str) -> bool:
    return os.environ.get(env_var, "") == "1"


def pytest_collection_modifyitems(config, items):
    skip_windows = pytest.mark.skip(
        reason="requires a real Windows machine (run on Windows: pytest -m requires_windows)")
    skip_keychain = pytest.mark.skip(
        reason="requires a functional unlocked OS keychain (opt in: ORBITAL_KEYCHAIN_TESTS=1 pytest -m requires_keychain)")
    skip_relay = pytest.mark.skip(
        reason="requires the relay server source at ./relay (deployed on Railway; not in this checkout)")
    skip_live_sandbox = pytest.mark.skip(
        reason="runs a REAL sandbox-exec against ~/Desktop and can EPERM-lock the dev tree "
               "(opt in from a throwaway account: ORBITAL_LIVE_SANDBOX_TESTS=1 pytest -m live_sandbox)")
    skip_live_daemon = pytest.mark.skip(
        reason="spawns a real claude/codex/uvicorn process and costs live turns "
               "(opt in: ORBITAL_LIVE_DAEMON_TESTS=1 pytest -m live_daemon)")

    has_relay_source = (_REPO_ROOT / "relay" / "src" / "index.ts").is_file()

    for item in items:
        if "requires_windows" in item.keywords and sys.platform != "win32":
            item.add_marker(skip_windows)
        if "requires_keychain" in item.keywords and not _opted_in("ORBITAL_KEYCHAIN_TESTS"):
            item.add_marker(skip_keychain)
        if "requires_relay" in item.keywords and not has_relay_source:
            item.add_marker(skip_relay)
        if "live_sandbox" in item.keywords and not _opted_in("ORBITAL_LIVE_SANDBOX_TESTS"):
            item.add_marker(skip_live_sandbox)
        if "live_daemon" in item.keywords and not _opted_in("ORBITAL_LIVE_DAEMON_TESTS"):
            item.add_marker(skip_live_daemon)


def _is_live(item) -> bool:
    return "live_daemon" in item.keywords and _opted_in("ORBITAL_LIVE_DAEMON_TESTS")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item):
    """Only a ``live_daemon`` test that was opted into may run a real CLI."""
    agent_cli_guard.set_live(_is_live(item))
    yield
    agent_cli_guard.set_live(False)


def pytest_sessionfinish(session):
    """A refusal after the last teardown (a leftover thread) still fails."""
    left = agent_cli_guard.unreported()
    if left:
        print("\n" + "\n".join(left))
        session.exitstatus = 1


@pytest.fixture(autouse=True)
def _no_installed_agent_clis(request, tmp_path_factory):
    """``create_app()`` sees no installed agent and starts no status sweep;
    any other attempt to run one is refused and fails the test here."""
    agent_cli_guard.allow_temp_root(tmp_path_factory.getbasetemp())
    if _is_live(request.node):
        yield
        return
    from agent_os.api import app as app_module

    engine = agent_cli_guard.without_installed_agents(app_module.SetupEngine)
    with patch.object(app_module, "SetupEngine", engine), \
            patch.object(app_module, "start_sub_agent_status"):
        yield
    agent_cli_guard.fail_on_refusals()


@pytest.fixture(autouse=True)
def _settings_routes_forget_the_last_app():
    """``create_app()`` puts its engine and stores into the settings module and
    nothing took them out, so a later test without an app (the feedback
    preview) read a dead app's agents and started codex and claude for their
    model lists. Each test leaves these as it found them."""
    from agent_os.api.routes import settings as routes

    names = ("_settings_store", "_credential_store", "_project_store", "_setup_engine",
             "_sub_agent_config_store", "_ws_manager", "_installer", "_sub_agent_manager",
             "_agent_updates")
    with patch.multiple(routes, **{name: getattr(routes, name) for name in names}):
        yield


@pytest.fixture
def own_home(tmp_path_factory, monkeypatch):
    """An empty user home under pytest's temp folder, for code that writes to
    ``~``: ``~/orbital/user_preferences.md``, ``~/.orbital/...`` and so on.
    Also drops what a shell started by the desktop app inherits: the real data
    folder and the phone relay the app would connect to."""
    for name in ("AGENT_OS_DATA_DIR", "AGENT_OS_PHONE_RELAY", "AGENT_OS_PHONE_DOMAIN"):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path_factory.mktemp("own-home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


@pytest.fixture(autouse=True)
def _app_tests_get_their_own_home(request):
    """Every test in a file that uses ``create_app`` gets ``own_home``: the
    real app reads and writes ``~/orbital`` and ``~/.orbital`` even when its
    ``data_dir`` is a temp folder. Not suite-wide: a few tests are about the
    real home (the sandbox profile, the telemetry temp-folder check)."""
    if not _is_live(request.node) and "create_app" in _source(request.path):
        request.getfixturevalue("own_home")


@functools.lru_cache(maxsize=None)
def _source(path) -> str:
    return Path(path).read_text(encoding="utf-8")


@pytest.fixture(autouse=True, scope="session")
def _disable_telemetry_sends():
    """Keep the whole suite off the production telemetry endpoint (spec 063 §7).

    Written into ``os.environ`` rather than via ``monkeypatch`` so daemons the
    tests spawn as subprocesses inherit it. Only ``TelemetrySender.start()``
    reads it — local spooling and ``run_cycle()`` are unaffected, so spool and
    rollup assertions are untouched.
    """
    previous = os.environ.get("AGENT_OS_TELEMETRY_DISABLED")
    os.environ["AGENT_OS_TELEMETRY_DISABLED"] = "1"
    yield
    if previous is None:
        os.environ.pop("AGENT_OS_TELEMETRY_DISABLED", None)
    else:
        os.environ["AGENT_OS_TELEMETRY_DISABLED"] = previous


@pytest.fixture(autouse=True)
def _bypass_daemon_pid_guard():
    """Bypass the create_app() singleton daemon PID guard for the whole suite."""
    with patch("agent_os.api.app.acquire_pid_file"):
        yield


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "real_start_check: run SetupEngine's spec 144 start check "
                   "instead of the suite-wide stub that accepts every candidate")


@pytest.fixture(autouse=True)
def _start_check_accepts_by_default(request):
    """Spec 144: resolution launches each candidate's version check before
    accepting it. Most resolver tests use placeholder files or a mocked
    ``shutil.which`` that cannot run, and count the launches they expect, so
    the check is stubbed to "starts" unless a test opts in with
    ``@pytest.mark.real_start_check`` (``test_start_check_144.py``)."""
    if request.node.get_closest_marker("real_start_check"):
        yield
        return
    with patch("agent_os.agents.setup_engine.SetupEngine._starts",
               lambda self, *a, **k: True):
        yield


@pytest.fixture(autouse=True)
def _no_real_sandbox_grant_refresh():
    """Keep create_app()'s startup hook off the real Windows ACLs (spec 109 D2)."""
    with patch("agent_os.api.app.schedule_sandbox_grant_refresh"):
        yield


# Spec 210: the daemon tells this computer from a phone by the caller's
# address. Starlette's TestClient reports itself as "testclient", which is no
# address at all, so every in-process client here states the address of the
# caller it stands for: 127.0.0.1, the desktop window. The guard itself is not
# weakened; a test that plays a phone or another device on the Wi-Fi passes
# ``client=("192.168.1.50", 50000)`` explicitly (tests/unit/test_phone_pairing_210.py).
def _loopback_test_clients():
    from starlette.testclient import TestClient

    if getattr(TestClient.__init__, "_orbital_loopback", False):
        return
    original = TestClient.__init__

    def __init__(self, app, *args, client=("127.0.0.1", 50000), **kwargs):
        original(self, app, *args, client=client, **kwargs)

    __init__._orbital_loopback = True
    TestClient.__init__ = __init__


_loopback_test_clients()
