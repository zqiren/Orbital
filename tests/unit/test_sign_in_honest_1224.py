# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""An agent that is signed out is never shown as ready (1224).

Cursor's sign-in had lapsed while ``agent status`` still said authenticated,
so Orbital listed it as ready and the hand-off died at session start with
``Authentication required``. Two ways the truth now gets in:

* a session START refused for the sign-in marks the agent, like a turn that
  failed on it;
* agents whose manifest names a ``session_check`` are asked, on the
  handshake's own process, one request that creates nothing. Only the
  explicit refusal reads as signed out.

Real processes throughout: a fake ACP agent whose behaviour a file decides.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent_os.agents import handshake as hs
from agent_os.agents.manifest import (
    AgentManifest, ManifestCredential, ManifestRuntime, ManifestSetup,
)
from agent_os.agents.registry import AgentRegistry
from agent_os.agents.setup_engine import SetupEngine, is_auth_failure_text
from agent_os.agents.setup_types import not_ready, status_ready
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
from agent_os.daemon_v2.sub_agent_visibility import resolve_visible_sub_agent_slugs

SLUG = "fake"
AUTH = {"code": -32000, "message": "Authentication required"}
MANIFESTS = os.path.join(os.path.dirname(hs.__file__), "manifests")

AGENT = """
    import json, os, sys, time
    here = os.path.dirname(os.path.abspath(__file__))
    for line in sys.stdin:
        req = json.loads(line)
        method = req.get("method")
        with open(os.path.join(here, "calls.log"), "a") as f:
            f.write(method + "\\n")
        with open(os.path.join(here, "mode.json")) as f:
            mode = json.load(f)
        if method == "initialize":
            reply = mode.get("initialize", {"result": {"protocolVersion": 1,
                "agentCapabilities": {"loadSession": True}}})
        else:
            reply = mode.get(method, {"error": {"code": -32601, "message": "Method not found"}})
        if reply == "hang":
            time.sleep(60)
        if reply == "exit":
            sys.exit(3)
        print(json.dumps({"jsonrpc": "2.0", "id": req.get("id"), **reply}), flush=True)
"""


class Rig:
    def __init__(self, tmp_path, *, session_check="session/list", status_check=True, required=True):
        self.dir = tmp_path
        self.script = tmp_path / "agent.py"
        self.script.write_text(textwrap.dedent(AGENT))
        self.mode()
        self.status_ok = True
        creds = [ManifestCredential(
            key="fake_auth", label="Fake", type="oauth_cli", required=True,
            check_command="agent status" if status_check else "",
            check_field="isAuthenticated" if status_check else "",
            check_value="true" if status_check else "",
            setup_command="agent login", **({"session_check": session_check} if session_check else {}))] if required else []
        manifest = AgentManifest(
            manifest_version="1", name="Fake", slug=SLUG, description="", author="t", version="1",
            runtime=ManifestRuntime(adapter="cli", command="agent", transport="acp-sdk",
                                    mode="pipe", args=[str(self.script)]),
            setup=ManifestSetup(check_command="agent --version", credentials=creds))
        self.registry = AgentRegistry()
        self.registry.register(manifest)
        self.engine = SetupEngine(registry=self.registry, data_dir=str(tmp_path))
        self.engine._resolved_paths[SLUG] = sys.executable
        self.events = []
        self.engine.set_status_listener(self.events.append)

    def mode(self, **replies):
        (self.dir / "mode.json").write_text(json.dumps(
            {k.replace("__", "/"): v for k, v in replies.items()}))

    def calls(self):
        log = self.dir / "calls.log"
        return log.read_text().split() if log.exists() else []

    def run(self, cmd, *a, **kw):
        out = "1.0.0\n"
        if "status" in str(cmd):
            # What Cursor prints with a lapsed sign-in.
            out = json.dumps({"isAuthenticated": self.status_ok,
                              "message": "Logged in (unable to fetch user details)"})
        return subprocess.CompletedProcess(args="", returncode=0, stdout=out, stderr="")

    def check(self):
        """One single-agent check, and what the cached list says after it."""
        return self.engine.refresh_agent(SLUG)

    def settle(self, want, timeout=15):
        """Wait for the background answer to reach the cached list."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self.engine.cached_status(SLUG)
            if status is not None and want(status):
                return status
            time.sleep(0.02)
        raise AssertionError(f"never settled: {self.engine.cached_status(SLUG)}")

    def manager(self):
        workspace = self.dir / "ws"
        workspace.mkdir(exist_ok=True)
        store = MagicMock()
        store.get_project.return_value = {"workspace": str(workspace)}
        return SubAgentManager(MagicMock(), registry=self.registry,
                               setup_engine=self.engine, project_store=store)

    def handoff_list(self):
        return resolve_visible_sub_agent_slugs(
            enabled_sub_agents=None, disabled_sub_agents=None,
            setup_engine=self.engine, ready_only=True)


@pytest.fixture
def rig(tmp_path):
    made = []

    def make(**kw):
        r = Rig(tmp_path, **kw)
        # ``subprocess.run`` only: the handshake's Popen stays real.
        p = patch("agent_os.agents.setup_engine.subprocess.run", side_effect=r.run)
        p.start()
        made.append(p)
        return r
    yield make
    for p in made:
        p.stop()


# ---------------------------------------------------------------- recogniser

@pytest.mark.parametrize("text", [
    "Authentication required",
    "Authentication required: Run `mcode login` and try again.",
    "Authentication required. Please run 'agent login' first",
    "Error: Authentication required",
    "some output\nError: Authentication required: Use /auth to sign in",
])
def test_the_recogniser_matches_authentication_required(text):
    assert is_auth_failure_text(text) is True


@pytest.mark.parametrize("text", [
    "I added a check so the endpoint answers 'Authentication required' to guests.",
    "The /admin route returns 401 Authentication required when no token is sent.",
    "Authentication required fields are now marked with a star.",
    "docker: Error response from daemon: authentication required",
    "Is authentication required here?",
])
def test_the_recogniser_leaves_ordinary_prose_alone(text):
    assert is_auth_failure_text(text) is False


# -------------------------------------------------- Part A: a refused start

@pytest.mark.asyncio
async def test_a_start_refused_for_the_sign_in_marks_the_agent(rig):
    r = rig(session_check="", status_check=False)
    r.engine.check_all(handshake_wait=15)
    assert r.handoff_list() == [SLUG]
    r.mode(session__new={"error": AUTH})

    answer = await r.manager().start("p", SLUG, session_id="s")

    assert answer.startswith("Error") and "not signed in" in answer
    assert "Authentication required" in answer
    status = r.engine.cached_status(SLUG)
    assert status_ready(status) is False
    assert not_ready(status) == {"reason": "auth_expired", "detail": "Authentication required"}
    assert r.handoff_list() == []
    assert r.events, "an open window is told"


@pytest.mark.asyncio
async def test_the_chat_row_and_telemetry_get_the_sign_in_reason(rig):
    r = rig(session_check="", status_check=False)
    r.engine.check_all(handshake_wait=15)
    r.mode(session__new={"error": AUTH})
    manager = r.manager()
    await manager.start("p", SLUG, session_id="s")
    assert manager.last_start_failure_meta("p", SLUG)["reason"] == "not_authenticated"


@pytest.mark.parametrize("reply", [
    "exit",
    {"error": {"code": -32000, "message": "Server overloaded"}},
    {"error": {"code": -32603, "message": "Internal error"}},
])
@pytest.mark.asyncio
async def test_an_ordinary_start_failure_marks_nothing(rig, reply):
    r = rig(session_check="", status_check=False)
    r.engine.check_all(handshake_wait=15)
    r.mode(session__new=reply)
    answer = await r.manager().start("p", SLUG, session_id="s")
    assert answer.startswith("Error: adapter start failed")
    assert status_ready(r.engine.cached_status(SLUG)) is True
    assert r.handoff_list() == [SLUG]


@pytest.mark.parametrize("exc", [TimeoutError("timed out"), FileNotFoundError("no such file")])
@pytest.mark.asyncio
async def test_a_timeout_or_a_missing_binary_marks_nothing(rig, exc):
    r = rig(session_check="", status_check=False)
    r.engine.check_all(handshake_wait=15)
    with patch("agent_os.agent.transports.acp_sdk_transport.ACPSDKTransport.start",
               side_effect=exc):
        answer = await r.manager().start("p", SLUG, session_id="s")
    assert answer.startswith("Error: adapter start failed")
    assert status_ready(r.engine.cached_status(SLUG)) is True


@pytest.mark.asyncio
async def test_a_refusal_while_offline_marks_nothing(rig, monkeypatch):
    r = rig(session_check="session/load", status_check=False)
    r.registry.get(SLUG).setup.credentials[0].session_check_host = "example.invalid"
    monkeypatch.setattr(hs, "host_reachable", lambda host: False)
    r.engine.check_all(handshake_wait=15)
    r.mode(session__new={"error": AUTH})
    answer = await r.manager().start("p", SLUG, session_id="s")
    assert answer.startswith("Error: adapter start failed")
    assert status_ready(r.engine.cached_status(SLUG)) is True


# ---------------------------------------------------- clearing the marker

def _marked(r):
    r.engine.check_all(handshake_wait=15)
    r.engine.note_auth_failure(SLUG, "Authentication required")
    assert status_ready(r.engine.cached_status(SLUG)) is False


@pytest.mark.asyncio
async def test_check_again_clears_the_marker(rig):
    from agent_os.api.routes import settings
    r = rig(session_check="", status_check=False)
    _marked(r)
    with patch.object(settings, "_setup_engine", r.engine), \
            patch("agent_os.platform.shell_path.merge_shell_path_into_environ"), \
            patch.object(r.engine, "invalidate_resolved_path"):
        entries = await settings.refresh_sub_agent_status()
    assert [e["ready"] for e in entries] == [True]
    assert r.engine.auth_expired(SLUG) is False


def test_check_again_clears_an_added_accounts_marker_too(rig):
    r = rig(session_check="", status_check=False)
    r.engine._account_failures.add((SLUG, "b"))
    r.engine.forget_auth_failures()
    assert r.engine.account_expired(SLUG, "b") is False


@pytest.mark.asyncio
async def test_a_successful_turn_clears_the_marker(rig):
    r = rig(session_check="", status_check=False)
    _marked(r)
    await r.manager()._on_prompt_turn_closed("p", SLUG, session_id="s", cause="success")
    assert status_ready(r.engine.cached_status(SLUG)) is True


@pytest.mark.asyncio
async def test_a_completed_login_clears_the_marker(rig, tmp_path):
    from agent_os.api.routes import settings
    r = rig(session_check="", status_check=False)
    _marked(r)
    login = tmp_path / "login.py"
    login.write_text("print('done')")
    with patch.object(settings, "_setup_engine", r.engine), \
            patch.object(settings, "_ws_manager", None):
        await settings._run_login_job(SLUG, "job", f'"{sys.executable}" "{login}"')
    assert status_ready(r.engine.cached_status(SLUG)) is True


# ------------------------------------------ Part B: the check up front

OK = {"result": {"sessions": []}}
NOT_FOUND = {"error": {"code": -32002, "message": "Resource not found"}}
UNKNOWN_SESSION = {"error": {"code": -32602, "message": "Invalid params: Unknown sessionId"}}
UNSUPPORTED = {"error": {"code": -32601, "message": "Method not found"}}
OTHER = {"error": {"code": -32603, "message": "Internal error"}}
BUSY = {"error": {"code": -32000, "message": "Server overloaded"}}


@pytest.mark.parametrize("reply,answer", [
    (OK, True), (NOT_FOUND, True), (UNKNOWN_SESSION, True),
    ({"error": AUTH}, False),
    ({"error": {"code": -32000, "message": "Authentication required: Run `x login`"}}, False),
    ({"error": {"code": -32603, "message": "Authentication required"}}, None),
    (UNSUPPORTED, None), (OTHER, None), (BUSY, None), ("exit", None), ("hang", None),
])
def test_what_each_answer_means(tmp_path, reply, answer):
    r = Rig(tmp_path)
    r.mode(session__list=reply)
    result = hs.acp_handshake([sys.executable, str(r.script)], cwd=str(tmp_path),
                              timeout=3 if reply == "hang" else 15,
                              session_check="session/list")
    assert result["state"] == "ok", "the check never decides whether the agent can be driven"
    assert result["signed_in"] is answer


@pytest.mark.parametrize("method", ["session/list", "session/load"])
@pytest.mark.parametrize("status_check", [True, False])
def test_an_explicit_refusal_reads_signed_out_before_any_turn(rig, method, status_check):
    r = rig(session_check=method, status_check=status_check)
    r.mode(**{method.replace("/", "__"): {"error": AUTH}})
    r.engine.check_all()
    status = r.settle(lambda s: not status_ready(s))
    assert not_ready(status) == {"reason": "signed_out", "detail": "Authentication required"}
    assert status.missing_credentials == ["fake_auth"]
    assert [a.action for a in status.setup_actions] == ["run_cli_auth"]
    assert status.credential_state is None  # "missing" would read "needs a key"
    assert r.handoff_list() == []
    assert "session/new" not in r.calls()


@pytest.mark.parametrize("reply", [OK, NOT_FOUND, UNSUPPORTED, OTHER, BUSY, "exit"])
@pytest.mark.parametrize("status_check", [True, False])
def test_anything_else_leaves_the_agent_ready(rig, reply, status_check):
    """Includes "unable to fetch user details" from the status command (Rig.run)."""
    r = rig(status_check=status_check)
    r.mode(session__list=reply)
    r.engine.check_all()
    assert status_ready(r.check()) is True
    assert r.handoff_list() == [SLUG]


def test_a_timeout_keeps_the_previous_answer(rig, monkeypatch):
    r = rig()
    r.mode(session__list={"error": AUTH})
    r.engine.check_all()
    r.settle(lambda s: not status_ready(s))
    monkeypatch.setattr(hs, "HANDSHAKE_TIMEOUT_S", 2.0)
    r.mode(session__list="hang")
    r.engine._probe_all(force=True, cause="settings", handshake_wait=15)
    assert status_ready(r.engine.cached_status(SLUG)) is False


def test_offline_the_question_is_not_asked(rig, monkeypatch):
    """Copilot answers "Authentication required" when it cannot reach GitHub."""
    r = rig()
    r.registry.get(SLUG).setup.credentials[0].session_check_host = "example.invalid"
    monkeypatch.setattr(hs, "host_reachable", lambda host: False)
    r.mode(session__list={"error": AUTH})
    r.engine.check_all()
    assert status_ready(r.check()) is True
    assert "session/list" not in r.calls()
    monkeypatch.setattr(hs, "host_reachable", lambda host: True)
    assert status_ready(r.check()) is False


def test_a_port_that_accepts_but_never_answers_is_not_reachable(monkeypatch):
    """A system-wide proxy accepts every connection, network or not."""
    import socket
    server = socket.create_server(("127.0.0.1", 0))
    real = socket.create_connection
    monkeypatch.setattr(hs.socket, "create_connection",
                        lambda addr, timeout: real(server.getsockname(), timeout=timeout))
    try:
        assert hs.host_reachable("example.invalid", timeout=0.3) is False
    finally:
        server.close()


def test_every_sweep_asks_again_and_a_sign_in_elsewhere_is_seen(rig):
    r = rig()
    r.mode(session__list={"error": AUTH})
    r.engine.check_all()
    r.settle(lambda s: not status_ready(s))
    r.events.clear()
    r.mode(session__list=OK)
    r.engine._probe_all(force=True, cause="focus")
    status = r.settle(status_ready)
    assert status.credentials_configured is True and status.setup_actions == []
    assert r.events, "an open window is told"


def test_the_sweep_does_not_wait_for_the_answer(rig):
    r = rig()
    r.mode(initialize="hang", session__list=OK)
    t0 = time.monotonic()
    r.engine.check_all()
    assert time.monotonic() - t0 < 2
    (r.dir / "mode.json").write_text("{}")


def test_one_process_answers_both_questions(rig):
    r = rig()
    r.mode(session__list=OK)
    r.engine.check_all(handshake_wait=15)
    assert r.calls().count("initialize") == 1
    assert r.calls().count("session/list") == 1


def test_a_later_hiccup_does_not_undo_a_good_handshake(rig):
    """The handshake verdict used to be kept until the binary changed. Asking
    again for the sign-in must not turn one bad start into "can't connect"."""
    r = rig()
    r.mode(session__list=OK)
    r.engine.check_all(handshake_wait=15)
    r.mode(initialize="exit")
    r.engine._probe_all(force=True, cause="settings", handshake_wait=15)
    assert status_ready(r.engine.cached_status(SLUG)) is True


def test_a_login_during_a_check_is_answered_by_a_newer_one(rig):
    """The answer in flight when the login finishes predates it."""
    r = rig()
    r.mode(session__list={"error": AUTH})
    entered, release = threading.Event(), threading.Event()
    real = hs.acp_handshake

    def slow(*a, **kw):
        result = real(*a, **kw)
        if not entered.is_set():
            entered.set()
            release.wait(10)
        return result
    with patch.object(hs, "acp_handshake", slow):
        r.engine.check_all()
        assert entered.wait(10)
        r.mode(session__list=OK)  # the user signs in
        threading.Timer(0.2, release.set).start()
        assert status_ready(r.check()) is True


def test_agents_without_the_opt_in_are_asked_once(rig):
    r = rig(session_check="")
    r.engine.check_all(handshake_wait=15)
    r.engine._probe_all(force=True, cause="settings", handshake_wait=15)
    assert r.calls() == ["initialize"]


def test_a_refused_start_is_confirmed_by_the_agents_own_check(rig):
    """The marker gives way to the check's own "signed out", so a sign-in in
    a terminal is seen by the next check without pressing Check again."""
    r = rig()
    r.mode(session__list=OK)
    r.engine.check_all(handshake_wait=15)
    r.mode(session__list={"error": AUTH})
    r.engine.note_auth_failure(SLUG, "Authentication required")
    r.settle(lambda s: (not_ready(s) or {}).get("reason") == "signed_out")
    r.mode(session__list=OK)
    r.engine._probe_all(force=True, cause="focus")
    r.settle(status_ready)


# ------------------------------------------------------- the shipped manifests

@pytest.fixture(scope="module")
def shipped():
    registry = AgentRegistry()
    registry.load_directory(MANIFESTS)
    return registry


def _checks(manifest):
    return {c.session_check for c in manifest.setup.credentials if c.session_check}


@pytest.mark.parametrize("slug,method,host", [
    ("cursor", "session/list", ""),
    ("kimi-code", "session/load", ""),
    ("minimax-code", "session/load", "agent.minimax"),
    ("copilot-cli", "session/load", "api.github.com"),
])
def test_opted_in_agents(shipped, slug, method, host):
    cred = shipped.get(slug).setup.credentials[0]
    assert cred.session_check == method
    assert cred.session_check_host.startswith(host) and bool(cred.session_check_host) == bool(host)


def test_nobody_else_is_opted_in(shipped):
    """OpenCode runs free models signed out; the others were never seen
    signed in, so a refusal from them is not proof (see the manifests)."""
    on = {m.slug for m in shipped.list_all() if _checks(m)}
    assert on == {"cursor", "kimi-code", "minimax-code", "copilot-cli"}


@pytest.mark.parametrize("reply", [OK, {"error": AUTH}, UNSUPPORTED])
def test_an_agent_whose_sign_in_is_optional_stays_ready(rig, reply):
    r = rig(required=False)
    r.mode(session__list=reply, session__load=reply)
    r.engine.check_all(handshake_wait=15)
    assert status_ready(r.engine.cached_status(SLUG)) is True
    assert r.calls() == ["initialize"]
