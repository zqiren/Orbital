# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 212 — several accounts under one agent (Claude Code, Codex).

Every test runs against temp folders: a fake HOME (so the "normal home"
``~/.claude`` / ``~/.codex`` is a scratch tree), a scratch accounts root,
and a fake vendor CLI that records the env it was run with. The real
``~/.claude``, ``~/.codex`` and Keychain are never touched.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import stat
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import agent_os
from agent_os.agent.session import Session
from agent_os.agents.registry import AgentRegistry
from agent_os.agents.setup_engine import SetupEngine
from agent_os.daemon_v2 import agent_accounts as aa
from agent_os.daemon_v2 import quota_store
from agent_os.daemon_v2.agent_accounts import AccountStore, HOME, decide_account
from agent_os.daemon_v2.models import make_session_key
from agent_os.daemon_v2.sub_agent_manager import SubAgentManager

MANIFESTS = os.path.join(os.path.dirname(agent_os.__file__), "agents", "manifests")

pytestmark = pytest.mark.skipif(sys.platform == "win32",
                                reason="POSIX fake CLI; Windows junctions need a Windows run")


# ---------------------------------------------------------------------------
# Fixtures: scratch HOME, sentinel normal home, fake CLI
# ---------------------------------------------------------------------------

FAKE_CLI = r'''#!{python}
import json, os, sys
var = os.environ.get("FAKE_HOME_VAR", "CLAUDE_CONFIG_DIR")
home = os.environ.get(var) or os.path.join(os.path.expanduser("~"), os.environ.get("FAKE_DEFAULT", ".claude"))
args = sys.argv[1:]
with open(os.environ["FAKE_CLI_LOG"], "a", encoding="utf-8") as f:
    f.write(json.dumps({{"argv": args, "var": os.environ.get(var), "home": home}}) + "\n")
marker = os.path.join(home, ".fake-login")
if "--version" in args:
    print("2.1.337 (Claude Code)"); sys.exit(0)
if args[:2] == ["auth", "status"] or args[:2] == ["login", "status"]:
    ok = os.path.exists(marker)
    email = open(marker, encoding="utf-8").read().strip() if ok else None
    print(json.dumps({{"loggedIn": ok, "email": email, "subscriptionType": "max" if ok else None}}))
    sys.exit(0 if ok else 1)
if args[:2] == ["auth", "login"] or args[:1] == ["login"]:
    print("Opening browser to sign in...")
    if os.environ.get("FAKE_LOGIN_WRITES", "1") == "1":
        os.makedirs(home, exist_ok=True)
        with open(marker, "w", encoding="utf-8") as f:
            f.write(os.environ.get("FAKE_EMAIL", "b@example.com"))
    sys.exit(int(os.environ.get("FAKE_LOGIN_RC", "0")))
if args[:2] == ["auth", "logout"] or args[:1] == ["logout"]:
    if os.path.exists(marker):
        os.remove(marker)
    print("Logged out"); sys.exit(0)
sys.exit(0)
'''


def _tree_digest(root: str) -> dict:
    """path -> (kind, sha256 / link target) for every entry under ``root``."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames + filenames:
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root)
            if os.path.islink(p):
                out[rel] = ("link", os.readlink(p))
            elif os.path.isdir(p):
                out[rel] = ("dir", None)
            else:
                with open(p, "rb") as f:
                    out[rel] = ("file", hashlib.sha256(f.read()).hexdigest())
    return out


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    c = h / ".claude"
    (c / "projects" / "-ws").mkdir(parents=True)
    (c / "skills" / "mine").mkdir(parents=True)
    (c / "settings.json").write_text('{"env": {"FROM_SETTINGS": "1"}}', encoding="utf-8")
    (c / "CLAUDE.md").write_text("normal instructions", encoding="utf-8")
    (c / "projects" / "-ws" / "T.jsonl").write_text('{"x": 1}\n', encoding="utf-8")
    (c / ".fake-login").write_text("a@example.com", encoding="utf-8")
    x = h / ".codex"
    (x / "sessions").mkdir(parents=True)
    (x / "config.toml").write_text('model = "gpt-5"\n', encoding="utf-8")
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))
    for var in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "CODEX_SQLITE_HOME"):
        monkeypatch.delenv(var, raising=False)
    return h


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    path = tmp_path / "bin" / "claude"
    path.parent.mkdir()
    path.write_text(FAKE_CLI.format(python=sys.executable), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "cli.log"
    monkeypatch.setenv("FAKE_CLI_LOG", str(log))

    def calls():
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    return SimpleNamespace(path=str(path), calls=calls)


@pytest.fixture
def engine(tmp_path, home, fake_cli):
    reg = AgentRegistry()
    reg.load_directory(MANIFESTS)
    eng = SetupEngine(reg, data_dir=str(tmp_path / "data"))
    eng.set_accounts_store(AccountStore(str(tmp_path / "accounts")))
    eng.resolve_binary = lambda m: fake_cli.path if m.slug == "claude-code" else None
    eng.check_dependencies = lambda m: (True, [])
    return eng


def _add_account(engine, slug="claude-code", *, email=None, signed_in=True,
                 provision=True) -> str:
    """List an added account whose folder is provisioned (links + copies)."""
    store = engine.accounts_store
    acct = store.new_id(slug)
    folder = store.folder_for(slug, acct)
    copies = {}
    if provision:
        os.makedirs(folder)
        copies = aa.provision(engine.account_spec(slug), engine.normal_home(slug),
                              folder, {}, refresh=True)
    else:
        os.makedirs(folder, exist_ok=True)
    if signed_in:
        with open(os.path.join(folder, ".fake-login"), "w", encoding="utf-8") as f:
            f.write(email or f"{acct}@example.com")
    store.add(slug, {"id": acct, "folder": folder, "email": email, "label": email,
                     "plan": None, "org": None, "added_at": "2026-12-09T00:00:00Z",
                     "copies": copies})
    return acct


# ---------------------------------------------------------------------------
# Upgrade safety: no list file = today, byte for byte
# ---------------------------------------------------------------------------

def test_no_list_file_spawn_env_unchanged_and_nothing_written(engine, tmp_path):
    cfg = engine.get_adapter_config("claude-code", str(tmp_path))
    assert "CLAUDE_CONFIG_DIR" not in cfg["env"]
    assert engine.listed_accounts("claude-code") == [HOME]
    assert engine.default_account("claude-code") == HOME
    # The status probe env is launch_env(home) = os.environ + the spawn env.
    assert engine.launch_env("claude-code") == {**os.environ, **cfg["env"]}
    engine.check_agent("claude-code")
    status = engine.cached_status("claude-code") or engine.check_agent("claude-code")
    assert status.accounts is None
    assert not os.path.exists(str(tmp_path / "accounts"))


def test_no_list_file_locate_card_home_stays_as_set(engine, tmp_path, fake_cli):
    engine._override_hits.add("claude-code")
    engine._override_for = lambda slug: {"binary": fake_cli.path,
                                         "env": {"CLAUDE_CONFIG_DIR": "/x/claude"}}
    cfg = engine.get_adapter_config("claude-code", str(tmp_path))
    assert cfg["env"]["CLAUDE_CONFIG_DIR"] == "/x/claude"
    assert engine.normal_home("claude-code") == "/x/claude"
    assert engine.launch_env("claude-code")["CLAUDE_CONFIG_DIR"] == "/x/claude"


def test_home_status_probe_runs_with_launch_env_home(engine, fake_cli, home):
    engine.check_agent("claude-code")
    status_calls = [c for c in fake_cli.calls() if c["argv"][:2] == ["auth", "status"]]
    assert status_calls and status_calls[-1]["var"] is None
    assert status_calls[-1]["home"] == str(home / ".claude")


def test_other_agents_keep_the_inherited_probe_env(engine):
    # Only an agent with an accounts section changes its probe env.
    assert engine._home_probe_env("cursor") is None
    assert engine.account_spec("cursor") is None


# ---------------------------------------------------------------------------
# launch_env and normal_home (7.3)
# ---------------------------------------------------------------------------

def test_added_account_env_is_byte_equal_to_the_list_and_beats_locate_card(engine, fake_cli, tmp_path):
    acct = _add_account(engine)
    folder = json.load(open(engine.accounts_store.path, encoding="utf-8"))[
        "agents"]["claude-code"]["accounts"][0]["folder"]
    engine._override_hits.add("claude-code")
    engine._override_for = lambda slug: {"binary": fake_cli.path,
                                         "env": {"CLAUDE_CONFIG_DIR": "/x/claude"}}
    env = engine.launch_env("claude-code", acct)
    assert env["CLAUDE_CONFIG_DIR"] == folder
    # The status probe of that account runs with exactly that folder.
    assert engine.probe_account("claude-code", acct) is True
    last = [c for c in fake_cli.calls() if c["argv"][:2] == ["auth", "status"]][-1]
    assert last["var"] == folder
    # The normal home is still the locate card's.
    assert engine.normal_home("claude-code") == "/x/claude"


def test_normal_home_honours_a_locate_card_in_links_and_copies(engine, fake_cli, tmp_path):
    other = tmp_path / "located"
    (other / "projects").mkdir(parents=True)
    (other / "settings.json").write_text('{"located": true}', encoding="utf-8")
    engine._override_hits.add("claude-code")
    engine._override_for = lambda slug: {"binary": fake_cli.path,
                                         "env": {"CLAUDE_CONFIG_DIR": str(other)}}
    acct = _add_account(engine)
    folder = engine.accounts_store.folder("claude-code", acct)
    assert os.readlink(os.path.join(folder, "projects")) == str(other / "projects")
    with open(os.path.join(folder, "settings.json"), encoding="utf-8") as f:
        assert json.load(f) == {"located": True}


def test_resume_precheck_looks_through_the_account_folder(engine, tmp_path, home):
    acct = _add_account(engine)
    mgr = SubAgentManager(process_manager=MagicMock())
    mgr._setup_engine = engine
    root_home = mgr._resume_home("claude-code", HOME)
    root_acct = mgr._resume_home("claude-code", acct)
    assert root_home == str(home / ".claude")
    assert root_acct == engine.accounts_store.folder("claude-code", acct)
    # The thread file of the normal home is reachable through the link.
    assert os.path.isfile(os.path.join(root_acct, "projects", "-ws", "T.jsonl"))


def test_codex_resume_source_path_takes_the_home(tmp_path):
    from agent_os.agent.transports.codex_transport import CodexTransport
    d = tmp_path / "acct" / "sessions" / "2026" / "12" / "09"
    d.mkdir(parents=True)
    (d / "rollout-2026-12-09T00-00-00-T1.jsonl").write_text("{}\n", encoding="utf-8")
    rec = {"session_id": "T1"}
    assert CodexTransport.resume_source_path(rec, home=str(tmp_path / "acct")) is not None
    assert CodexTransport.resume_source_path(rec, home=str(tmp_path / "nope")) is None


# ---------------------------------------------------------------------------
# Provisioning, the copy rule, nothing deleted (7.4)
# ---------------------------------------------------------------------------

def test_provisioning_links_and_copies_and_leaves_the_normal_home(engine, home):
    before = _tree_digest(str(home / ".claude"))
    acct = _add_account(engine, signed_in=False)
    folder = engine.accounts_store.folder("claude-code", acct)
    spec = engine.account_spec("claude-code")
    for item in spec.linked:
        assert os.path.islink(os.path.join(folder, item))
        assert os.readlink(os.path.join(folder, item)) == str(home / ".claude" / item)
    assert open(os.path.join(folder, "settings.json"), encoding="utf-8").read() == \
        '{"env": {"FROM_SETTINGS": "1"}}'
    after = _tree_digest(str(home / ".claude"))
    # Only missing history directories were created, empty.
    added = {k: v for k, v in after.items() if k not in before}
    assert all(v == ("dir", None) for v in added.values())
    assert set(added) <= set(spec.linked)
    assert {k: v for k, v in after.items() if k in before} == before


def _copies_digest(folder, names):
    return {n: (open(os.path.join(folder, n), "rb").read()
                if os.path.isfile(os.path.join(folder, n)) else None) for n in names}


def test_copy_rule_every_branch(tmp_path):
    normal = tmp_path / "normal"
    folder = tmp_path / "acct"
    normal.mkdir()
    folder.mkdir()
    (normal / "settings.json").write_bytes(b"v1")
    copies = aa.refresh_copies(["settings.json"], str(normal), str(folder), {})
    assert (folder / "settings.json").read_bytes() == b"v1"
    # Unchanged copy, normal file changed: replaced.
    (normal / "settings.json").write_bytes(b"v2")
    copies = aa.refresh_copies(["settings.json"], str(normal), str(folder), copies)
    assert (folder / "settings.json").read_bytes() == b"v2"
    assert copies["settings.json"] == hashlib.sha256(b"v2").hexdigest()
    # Vendor changed the copy: renamed aside, normal file put in.
    (folder / "settings.json").write_bytes(b"vendor")
    copies = aa.refresh_copies(["settings.json"], str(normal), str(folder), copies)
    kept = [p for p in os.listdir(folder) if p.startswith("settings.json.orbital-kept-")]
    assert len(kept) == 1 and (folder / kept[0]).read_bytes() == b"vendor"
    assert (folder / "settings.json").read_bytes() == b"v2"
    # Normal file absent: the copy is set aside, the hash dropped.
    os.remove(normal / "settings.json")
    copies = aa.refresh_copies(["settings.json"], str(normal), str(folder), copies)
    assert not (folder / "settings.json").exists()
    assert "settings.json" not in copies
    assert len([p for p in os.listdir(folder) if ".orbital-kept-" in p]) == 2
    # Normal file reappears: copied in.
    (normal / "settings.json").write_bytes(b"v3")
    copies = aa.refresh_copies(["settings.json"], str(normal), str(folder), copies)
    assert (folder / "settings.json").read_bytes() == b"v3"
    # The normal file was only ever read.
    assert (normal / "settings.json").read_bytes() == b"v3"


def test_copy_write_interrupted_between_write_and_replace_keeps_the_old_copy(tmp_path, monkeypatch):
    normal = tmp_path / "normal"
    folder = tmp_path / "acct"
    normal.mkdir()
    folder.mkdir()
    (normal / "settings.json").write_bytes(b"old")
    copies = aa.refresh_copies(["settings.json"], str(normal), str(folder), {})
    (normal / "settings.json").write_bytes(b"new")
    real_replace = os.replace
    seen = []

    def boom(src, dst):
        seen.append((src, dst))
        if os.path.basename(dst) == "settings.json":
            assert open(src, "rb").read() == b"new"  # written to a temp first
            raise OSError("interrupted")
        return real_replace(src, dst)
    monkeypatch.setattr(aa.os, "replace", boom)
    with pytest.raises(OSError):
        aa.refresh_copies(["settings.json"], str(normal), str(folder), copies)
    assert (folder / "settings.json").read_bytes() == b"old"
    assert seen and os.path.dirname(seen[0][0]) == str(folder)


def test_copies_refresh_only_at_a_worker_start_with_none_running(engine, fake_cli, home):
    acct = _add_account(engine)
    folder = engine.accounts_store.folder("claude-code", acct)
    names = engine.account_spec("claude-code").copied
    (home / ".claude" / "settings.json").write_text('{"changed": 1}', encoding="utf-8")
    before = _copies_digest(folder, names)
    # Status, probes: no provisioning.
    engine.probe_account("claude-code", acct)
    engine.check_agent("claude-code")
    engine.launch_env("claude-code", acct)
    assert _copies_digest(folder, names) == before
    mgr = SubAgentManager(process_manager=MagicMock())
    mgr._setup_engine = engine
    # Another worker on the same account is running: copies left as they are.
    other = SimpleNamespace(_account=(acct, folder), is_alive=lambda: True)
    mgr._adapters[make_session_key("p", "other")] = {"claude-code": other}
    mgr._provision_for_spawn("claude-code", acct)
    assert _copies_digest(folder, names) == before
    # None running: refreshed.
    mgr._adapters.clear()
    mgr._provision_for_spawn("claude-code", acct)
    assert open(os.path.join(folder, "settings.json"), encoding="utf-8").read() == '{"changed": 1}'


def test_a_removed_link_is_recreated_at_a_worker_start(engine):
    acct = _add_account(engine)
    folder = engine.accounts_store.folder("claude-code", acct)
    os.unlink(os.path.join(folder, "plans"))
    mgr = SubAgentManager(process_manager=MagicMock())
    mgr._setup_engine = engine
    mgr._provision_for_spawn("claude-code", acct)
    assert os.path.islink(os.path.join(folder, "plans"))


def test_nothing_under_the_accounts_root_is_ever_deleted(engine, tmp_path, monkeypatch):
    root = str(tmp_path / "accounts")
    deleted = []
    import shutil
    for mod, name in ((os, "remove"), (os, "unlink"), (os, "rmdir"), (shutil, "rmtree")):
        real = getattr(mod, name)

        def spy(path, *a, _real=real, _name=name, **k):
            if str(path).startswith(root) and ".orbital-tmp-" not in str(path):
                deleted.append((_name, str(path)))
            return _real(path, *a, **k)
        monkeypatch.setattr(mod, name, spy)
    acct = _add_account(engine)
    engine.probe_account("claude-code", acct)
    mgr = SubAgentManager(process_manager=MagicMock())
    mgr._setup_engine = engine
    mgr._provision_for_spawn("claude-code", acct)
    engine.accounts_store.remove("claude-code", acct)
    assert deleted == []
    assert os.path.isdir(os.path.join(root, "claude-code", acct))


# ---------------------------------------------------------------------------
# effective_account (7.2)
# ---------------------------------------------------------------------------

def test_decide_rules_1_to_4():
    yes = lambda a: True  # noqa: E731
    assert decide_account(listed=[HOME], default=HOME, recorded="x",
                          has_thread=False, eligible=yes) == HOME
    assert decide_account(listed=[HOME, "b"], default=HOME, recorded="b",
                          has_thread=True, eligible=lambda a: False) == "b"
    assert decide_account(listed=[HOME, "b"], default="b", recorded=None,
                          has_thread=True, eligible=yes) == HOME
    assert decide_account(listed=[HOME, "b"], default="b", recorded=None,
                          has_thread=False, eligible=yes) == "b"
    # Default not eligible: first eligible in list order.
    assert decide_account(listed=[HOME, "b", "c"], default=HOME, recorded=None,
                          has_thread=False, eligible=lambda a: a == "c") == "c"
    # None eligible: the default.
    assert decide_account(listed=[HOME, "b"], default="b", recorded=None,
                          has_thread=False, eligible=lambda a: False) == "b"
    # A recorded account no longer listed: rule 4.
    assert decide_account(listed=[HOME, "b"], default=HOME, recorded="gone",
                          has_thread=True, eligible=yes) == HOME


def _session(tmp_path, name="s1"):
    s = Session.new(name, str(tmp_path / "ws"))
    s.append({"role": "user", "content": "hi", "source": "user"})
    return s


def _mgr(engine, session):
    mgr = SubAgentManager(process_manager=MagicMock())
    mgr._setup_engine = engine
    mgr._session_resolver = lambda pid, sid: session
    return mgr


@pytest.fixture
def quota(tmp_path):
    store = quota_store.QuotaStore(None)
    quota_store.install(store)
    yield store
    quota_store.install(None)
    quota_store.install_accounts_view(None)


def _limit(store, key, seconds=3600):
    from datetime import datetime, timezone
    store.mark_limited(key, datetime.fromtimestamp(
        time.time() + seconds, tz=timezone.utc).isoformat())


def _sweep(engine):
    engine._check_all_cache = ([engine.check_agent("claude-code")], 0.0)


def test_effective_account_rules_with_a_real_engine(engine, tmp_path, quota):
    _sweep(engine)  # home signed in
    s = _session(tmp_path)
    mgr = _mgr(engine, s)
    # Rule 1: no added account.
    assert mgr.effective_account("p", "s1", "claude-code") == HOME
    b = _add_account(engine)
    engine.probe_account("claude-code", b)
    # Rule 4: default home, eligible.
    assert mgr.effective_account("p", "s1", "claude-code") == HOME
    engine.accounts_store.set_default("claude-code", b)
    assert mgr.effective_account("p", "s1", "claude-code") == b
    # Default limited with a known reset: first pick-eligible (home).
    _limit(quota, f"claude-code@{b}")
    assert mgr.effective_account("p", "s1", "claude-code") == HOME
    # Rule 2: an explicit record on a limited account is kept.
    mgr.set_session_account("p", "s1", "claude-code", b)
    assert mgr.effective_account("p", "s1", "claude-code") == b
    assert Session.load(s._filepath).sub_agent_accounts == {"claude-code": b}


def test_thread_without_record_stays_on_home(engine, tmp_path):
    _sweep(engine)
    b = _add_account(engine)
    engine.probe_account("claude-code", b)
    engine.accounts_store.set_default("claude-code", b)
    s = _session(tmp_path)
    s.sub_agent_threads["claude-code"] = {"session_id": "T"}
    assert _mgr(engine, s).effective_account("p", "s1", "claude-code") == HOME


def test_default_not_signed_in_picks_the_first_signed_in(engine, tmp_path, home):
    _sweep(engine)
    b = _add_account(engine, signed_in=False)
    c = _add_account(engine)
    engine.probe_account("claude-code", b)
    engine.probe_account("claude-code", c)
    engine.accounts_store.set_default("claude-code", b)
    s = _session(tmp_path)
    assert _mgr(engine, s).effective_account("p", "s1", "claude-code") == HOME
    os.remove(home / ".claude" / ".fake-login")
    engine.check_agent("claude-code")
    engine._check_all_cache = ([engine.check_agent("claude-code")], 0.0)
    assert _mgr(engine, s).effective_account("p", "s1", "claude-code") == c


# ---------------------------------------------------------------------------
# Readiness vs Orbital's picks (7.6, 7.9)
# ---------------------------------------------------------------------------

def test_default_expired_b_signed_in_agent_ready_and_new_session_gets_b(engine, tmp_path):
    from agent_os.agents.setup_types import status_ready
    from agent_os.daemon_v2.sub_agent_visibility import worker_ready
    b = _add_account(engine)
    status = engine.check_agent("claude-code")
    engine._check_all_cache = ([status], 0.0)
    engine.probe_account("claude-code", b)
    engine.note_auth_failure("claude-code", "OAuth token has expired")
    status = engine.cached_status("claude-code")
    assert status.auth_expired is True
    assert status_ready(status) and worker_ready(status)
    s = _session(tmp_path)
    assert _mgr(engine, s).effective_account("p", "s1", "claude-code") == b


def test_every_account_limited_agent_ready_picks_fall_back_to_default(engine, tmp_path, quota):
    from agent_os.agents.setup_types import status_ready
    from agent_os.daemon_v2.sub_agent_visibility import worker_ready
    b = _add_account(engine)
    status = engine.check_agent("claude-code")
    engine._check_all_cache = ([status], 0.0)
    quota_store.install_accounts_view(lambda slug: [
        (aa.quota_key(slug, a), engine.account_signed_in(slug, a))
        for a in engine.listed_accounts(slug)])
    _limit(quota, "claude-code")
    _limit(quota, f"claude-code@{b}")
    assert quota_store.avoids("claude-code") is True
    assert status_ready(engine.cached_status("claude-code"))
    assert worker_ready(engine.cached_status("claude-code"))
    s = _session(tmp_path)
    assert _mgr(engine, s).effective_account("p", "s1", "claude-code") == HOME


def test_one_of_two_limited_agent_not_avoided(engine, quota):
    b = _add_account(engine)
    engine._check_all_cache = ([engine.check_agent("claude-code")], 0.0)
    engine.probe_account("claude-code", b)
    quota_store.install_accounts_view(lambda slug: [
        (aa.quota_key(slug, a), engine.account_signed_in(slug, a))
        for a in engine.listed_accounts(slug)])
    _limit(quota, "claude-code")
    assert quota_store.avoids("claude-code") is False
    assert quota_store.avoids_account("claude-code") is True
    assert quota_store.avoids_account(f"claude-code@{b}") is False


def test_worker_ready_never_reads_avoids(monkeypatch):
    from agent_os.daemon_v2 import sub_agent_visibility as vis
    called = []
    monkeypatch.setattr(quota_store, "avoids", lambda *a: called.append(a) or True)
    status = SimpleNamespace(slug="claude-code", installed=True, dependencies_met=True,
                             credentials_configured=True, update_needed=False,
                             auth_expired=False, handshake=None, refusal=None,
                             accounts=[{"id": "home", "signed_in": True}])
    assert vis.worker_ready(status) is True
    assert called == []


def test_quota_keys_and_turn_failure_by_account(quota):
    from agent_os.daemon_v2.quota_store import note_turn_failure, note_turn_success
    out = note_turn_failure("claude-code", "x", reason="usage_limit", key="claude-code@b1")
    assert out["account_id"] == "b1"
    assert quota.is_limited("claude-code@b1") and not quota.is_limited("claude-code")
    assert quota.get("claude-code@b1")["account"] == "b1"
    note_turn_success("claude-code", "claude-code@b1")
    assert not quota.is_limited("claude-code@b1")
    # No key: today's behaviour, keyed by slug, no account_id.
    out = note_turn_failure("claude-code", "x", reason="usage_limit")
    assert "account_id" not in out and quota.is_limited("claude-code")


def test_publish_with_the_adapter_key(quota):
    quota_store.publish_codex_snapshot({"primary": {"usedPercent": 10, "windowDurationMins": 300}},
                                       key="codex@b1")
    assert quota.get("codex@b1")["windows"][0]["used_pct"] == 10.0
    assert quota.get("codex") is None
    quota_store.publish_codex_snapshot({"secondary": {"usedPercent": 20, "windowDurationMins": 10080}},
                                       push=True, key="codex@b1")
    assert len(quota.get("codex@b1")["windows"]) == 2
    assert aa.split_quota_key("codex@b1") == ("codex", "b1")
    assert aa.split_quota_key("codex") == ("codex", HOME)


# ---------------------------------------------------------------------------
# Spawn: env, record, stale -> rebuild with resume
# ---------------------------------------------------------------------------

class _Adapter:
    def __init__(self, account):
        self._spawn_fingerprint = None
        self._session_params = {}
        self._account = account
        self._idle = True

    def is_alive(self):
        return True


def test_switch_makes_the_worker_stale_and_rebuilds_with_resume(engine, tmp_path):
    engine._check_all_cache = ([engine.check_agent("claude-code")], 0.0)
    b = _add_account(engine)
    folder = engine.accounts_store.folder("claude-code", b)
    s = _session(tmp_path)
    mgr = _mgr(engine, s)
    mgr._project_store = MagicMock()
    mgr._project_store.get_project.return_value = {"workspace": str(tmp_path)}
    old = _Adapter((HOME, None))
    mgr._adapters[make_session_key("p", "s1")] = {"claude-code": old}
    assert asyncio.run(mgr._spawn_config_stale("p", "claude-code", old, session_id="s1")) is False
    mgr.note_session_account("p", "s1", "claude-code", b)
    assert asyncio.run(mgr._spawn_config_stale("p", "claude-code", old, session_id="s1")) is True
    calls = {"stop": 0, "start": []}

    async def fake_stop(project_id, handle, *, session_id=None):
        calls["stop"] += 1
        mgr._adapters[make_session_key(project_id, session_id)].pop(handle, None)

    async def fake_start(project_id, handle, depth=0, *, session_id=None, announce=True,
                         fresh=False, pinned=False, initiator="management_agent"):
        calls["start"].append(fresh)
        new = _Adapter((b, folder))
        new._transport = SimpleNamespace(dispatch=lambda m: None)
        new._resume_status = ("resumed", None)
        mgr._adapters[make_session_key(project_id, session_id)][handle] = new
        return "Started"

    async def fake_dispatch(*a, **k):
        return None
    mgr.stop = fake_stop
    mgr.start = fake_start
    mgr._dispatch_prompt_locked = fake_dispatch
    asyncio.run(mgr.send("p", "claude-code", "next", session_id="s1"))
    assert calls["stop"] == 1 and calls["start"] == [False]


def test_mid_turn_switch_waits_for_the_turn(engine, tmp_path):
    engine._check_all_cache = ([engine.check_agent("claude-code")], 0.0)
    b = _add_account(engine)
    s = _session(tmp_path)
    mgr = _mgr(engine, s)
    old = _Adapter((HOME, None))
    mgr._adapters[make_session_key("p", "s1")] = {"claude-code": old}
    mgr.note_session_account("p", "s1", "claude-code", b)
    mgr._prompt_active.add(("p", "s1", "claude-code"))
    stopped = []

    async def fake_stop(*a, **k):
        stopped.append(1)
    mgr.stop = fake_stop
    out = asyncio.run(mgr.send("p", "claude-code", "next", session_id="s1"))
    assert "queued" in out and stopped == []


def test_signed_out_added_account_rebuilds_on_the_default_and_keeps_the_folder(engine, tmp_path):
    engine._check_all_cache = ([engine.check_agent("claude-code")], 0.0)
    b = _add_account(engine)
    folder = engine.accounts_store.folder("claude-code", b)
    s = _session(tmp_path)
    mgr = _mgr(engine, s)
    mgr.set_session_account("p", "s1", "claude-code", b)
    old = _Adapter((b, folder))
    assert asyncio.run(mgr._spawn_config_stale("p", "claude-code", old, session_id="s1")) is False
    engine.accounts_store.remove("claude-code", b)
    assert mgr.effective_account("p", "s1", "claude-code") == HOME
    assert asyncio.run(mgr._spawn_config_stale("p", "claude-code", old, session_id="s1")) is True
    assert os.path.isdir(folder)


def test_removing_the_default_moves_it_to_the_next_listed(engine):
    b = _add_account(engine)
    c = _add_account(engine)
    store = engine.accounts_store
    store.set_default("claude-code", b)
    assert store.remove("claude-code", b) == c
    store.set_default("claude-code", c)
    assert store.remove("claude-code", c) == HOME
    assert store.default("claude-code") == HOME


def test_spawn_sets_the_account_env_records_it_and_provisions(engine, tmp_path, monkeypatch):
    """The real ``_start_from_registry`` up to the transport start."""
    engine._check_all_cache = ([engine.check_agent("claude-code")], 0.0)
    b = _add_account(engine)
    folder = engine.accounts_store.folder("claude-code", b)
    s = _session(tmp_path)
    mgr = _mgr(engine, s)
    mgr._registry = engine._registry
    mgr._project_store = MagicMock()
    mgr._project_store.get_project.return_value = {"workspace": ""}
    # No record: Orbital's own pick (the default, B) — and the spawn writes it.
    engine.probe_account("claude-code", b)
    engine.accounts_store.set_default("claude-code", b)
    started = {}

    class FakeAdapter:
        def __init__(self, **kw):
            self.kw = kw

        def is_idle(self):
            return True

        async def start(self, config):
            started["env"] = dict(config.env)

        def is_alive(self):
            return True
    from agent_os.daemon_v2 import sub_agent_manager as sam
    monkeypatch.setattr(sam, "CLIAdapter", FakeAdapter)
    mgr._process_manager = MagicMock()
    mgr._process_manager.start = MagicMock(side_effect=lambda *a, **k: asyncio.sleep(0))
    mgr._resolve_transport = lambda *a, **k: SimpleNamespace(quota_key="claude-code",
                                                             _resume_session_id=None)
    out = asyncio.run(mgr._start_from_registry("p", "claude-code", session_id="s1"))
    assert out.startswith("Started"), out
    assert started["env"]["CLAUDE_CONFIG_DIR"] == folder
    adapter = mgr._adapters[make_session_key("p", "s1")]["claude-code"]
    assert adapter._account == (b, folder)
    assert adapter._quota_key == f"claude-code@{b}"
    assert Session.load(s._filepath).sub_agent_accounts == {"claude-code": b}


def test_spawn_on_home_without_accounts_writes_nothing_and_adds_no_env(engine, tmp_path, monkeypatch):
    engine._check_all_cache = ([engine.check_agent("claude-code")], 0.0)
    s = _session(tmp_path)
    mgr = _mgr(engine, s)
    mgr._registry = engine._registry
    mgr._project_store = MagicMock()
    mgr._project_store.get_project.return_value = {"workspace": ""}
    started = {}

    class FakeAdapter:
        def __init__(self, **kw):
            pass

        async def start(self, config):
            started["env"] = dict(config.env)

        def is_alive(self):
            return True

        def is_idle(self):
            return True
    from agent_os.daemon_v2 import sub_agent_manager as sam
    monkeypatch.setattr(sam, "CLIAdapter", FakeAdapter)
    mgr._process_manager = MagicMock()
    mgr._process_manager.start = MagicMock(side_effect=lambda *a, **k: asyncio.sleep(0))
    mgr._resolve_transport = lambda *a, **k: SimpleNamespace(quota_key="claude-code",
                                                             _resume_session_id=None)
    asyncio.run(mgr._start_from_registry("p", "claude-code", session_id="s1"))
    expected = engine.get_adapter_config("claude-code", "")["env"]
    expected.pop("CLAUDECODE", None)
    assert started["env"] == expected
    assert "CLAUDE_CONFIG_DIR" not in started["env"]
    assert Session.load(s._filepath).sub_agent_accounts == {}
    raw = open(s._filepath, encoding="utf-8").readline()
    assert "sub_agent_accounts" not in raw


def test_home_signed_out_session_on_home_gets_todays_sign_in_failure(engine, tmp_path, home):
    b = _add_account(engine)
    os.remove(home / ".claude" / ".fake-login")
    engine._check_all_cache = ([engine.check_agent("claude-code")], 0.0)
    engine.probe_account("claude-code", b)
    s = _session(tmp_path)
    mgr = _mgr(engine, s)
    mgr._project_store = MagicMock()
    mgr._project_store.get_project.return_value = {"workspace": ""}
    mgr.set_session_account("p", "s1", "claude-code", HOME)
    manifest = engine._registry.get("claude-code")
    out = asyncio.run(mgr._pre_dispatch_gate("p", "claude-code", manifest,
                                             started=time.monotonic(), account=HOME))
    assert out and "not signed in" in out
    # A new session lands on the signed-in added account; its gate passes.
    s2 = _session(tmp_path, "s2")
    assert _mgr(engine, s2).effective_account("p", "s2", "claude-code") == b
    assert asyncio.run(mgr._pre_dispatch_gate("p", "claude-code", manifest,
                                              started=time.monotonic(), account=b)) is None
    # Default stays home.
    assert engine.default_account("claude-code") == HOME


# ---------------------------------------------------------------------------
# Session meta: field, fork, never in sub_agent_params
# ---------------------------------------------------------------------------

def test_session_pin_and_account_in_one_meta_write(tmp_path, monkeypatch):
    s = _session(tmp_path)
    writes = []
    real = s._apply_meta_fields
    monkeypatch.setattr(s, "_apply_meta_fields",
                        lambda **f: (writes.append(dict(f)), real(**f)))
    s.set_pinned_target_and_account("claude-code", "claude-code", "b1")
    assert writes == [{"pinned_target": "claude-code",
                       "sub_agent_accounts": {"claude-code": "b1"}}]
    loaded = Session.load(s._filepath)
    assert loaded.pinned_target == "claude-code"
    assert loaded.sub_agent_accounts == {"claude-code": "b1"}
    assert loaded.sub_agent_params == {}


def test_fork_copies_the_accounts():
    from agent_os.agent.session import ForkCut, fork_session_lines
    cut = ForkCut({"sub_agent_accounts": {"codex": "b1"}, "sub_agent_params": {}},
                  {}, [], {"target": "codex"}, [])
    meta = json.loads(fork_session_lines(cut, session_uuid="n", name=None,
                                         parent_session_id="p", at="x")[0])
    assert meta["sub_agent_accounts"] == {"codex": "b1"}


def test_codex_transport_never_sends_thread_revert():
    import re
    src = open(os.path.join(os.path.dirname(agent_os.__file__), "agent", "transports",
                            "codex_transport.py"), encoding="utf-8").read()
    methods = set(re.findall(r'"((?:thread|turn)/[A-Za-z/]+)"', src))
    assert "thread/revert" not in methods
    sent_thread = {m for m in methods if m.startswith("thread/")}
    # Every thread method it can send: none moves a rollout pointer (7.5).
    # thread/delete (spec 224) is sent only for a record fork's own thread,
    # and only if Codex wrote it to disk despite ``ephemeral``.
    assert sent_thread <= {"thread/start", "thread/resume", "thread/fork", "thread/delete",
                           "thread/name/set", "thread/unsubscribe",
                           "thread/started", "thread/tokenUsage/updated",
                           "thread/status/changed", "thread/name/updated",
                           "thread/closed", "thread/archived", "thread/compacted"}, sent_thread


# ---------------------------------------------------------------------------
# Routes (TestClient against create_app with scratch HOME + accounts root)
# ---------------------------------------------------------------------------

@pytest.fixture
def client(tmp_path, home, fake_cli, monkeypatch):
    from fastapi.testclient import TestClient
    from agent_os.api.app import create_app
    from agent_os.api.routes import settings as settings_routes
    from agent_os.agents import setup_engine as se
    monkeypatch.setattr(se.SetupEngine, "resolve_binary",
                        lambda self, m: fake_cli.path if m.slug == "claude-code" else None)
    monkeypatch.setattr(se.SetupEngine, "check_dependencies", lambda self, m: (True, []))

    async def _no_live(*_a, **_k):
        return None
    monkeypatch.setattr(settings_routes, "_claude_live_models", _no_live)
    monkeypatch.setattr(settings_routes, "_codex_live_models", _no_live)
    app = create_app(data_dir=str(tmp_path / "data"),
                     accounts_root=str(tmp_path / "accounts"))
    with TestClient(app) as c:
        c.engine = settings_routes._setup_engine
        c.events = []
        ws = settings_routes._ws_manager
        real = ws.broadcast_global
        monkeypatch.setattr(ws, "broadcast_global",
                            lambda e: (c.events.append(e), real(e)))
        yield c
    quota_store.install(None)
    quota_store.install_accounts_view(None)


def _wait_job(client, job_id, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        jobs = {j["job_id"]: j for j in client.get("/api/v2/settings/sub-agents/login-jobs").json()}
        if jobs.get(job_id, {}).get("status") not in (None, "running"):
            return jobs[job_id]
        time.sleep(0.1)
    raise AssertionError("login job did not finish")


def _entry(client, slug="claude-code"):
    return next(e for e in client.get("/api/v2/settings/sub-agents").json() if e["slug"] == slug)


def _project(client, tmp_path):
    ws = str(tmp_path / "ws212")
    os.makedirs(ws, exist_ok=True)
    r = client.post("/api/v2/projects", json={"name": "p212", "workspace": ws,
                                              "model": "gpt-4", "api_key": "k"})
    assert r.status_code == 201, r.text
    return r.json()["project_id"]


def test_one_account_card_is_todays_plus_add(client):
    e = _entry(client)
    assert e["can_add_account"] is True
    assert [a["id"] for a in e["accounts"]] == ["home"]
    assert e["accounts"][0]["signed_in"] is True and e["accounts"][0]["is_default"]
    avail = next(a for a in client.get("/api/v2/agents/available").json()
                 if a["slug"] == "claude-code")
    assert [a["id"] for a in avail["accounts"]] == ["home"]
    # Agents without an accounts section gain nothing.
    other = next(e for e in client.get("/api/v2/settings/sub-agents").json()
                 if e["slug"] == "cursor")
    assert "accounts" not in other and "can_add_account" not in other


def test_add_account_signs_in_its_own_folder_and_lists_a_row(client, tmp_path, fake_cli, home,
                                                          monkeypatch):
    sentinel = _tree_digest(str(home / ".claude"))
    monkeypatch.setenv("FAKE_EMAIL", "a@example.com")  # same email as home
    r = client.post("/api/v2/settings/sub-agents/claude-code/accounts")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "running" and body["account_id"]
    job = _wait_job(client, body["job_id"])
    assert job["status"] == "complete" and job["verified"] is True
    rows = json.load(open(tmp_path / "accounts" / "accounts.json", encoding="utf-8"))[
        "agents"]["claude-code"]["accounts"]
    assert [r["id"] for r in rows] == [body["account_id"]]
    folder = rows[0]["folder"]
    login = [c for c in fake_cli.calls() if c["argv"][:2] == ["auth", "login"]][-1]
    assert login["var"] == folder
    # Same email as home: a second row anyway (no identity matching).
    e = _entry(client)
    assert [a["id"] for a in e["accounts"]] == ["home", body["account_id"]]
    assert e["accounts"][1]["email"] == "a@example.com"
    complete = [ev for ev in client.events if ev.get("type") == "login.complete"][-1]
    assert complete["account_id"] == body["account_id"]
    assert complete["account"]["id"] == body["account_id"]
    assert any(ev.get("type") == "agent.accounts_updated" for ev in client.events)
    # The normal home: only missing history dirs created, nothing else moved.
    after = _tree_digest(str(home / ".claude"))
    assert {k: v for k, v in after.items() if k in sentinel} == sentinel


def test_add_account_failed_sign_in_lists_no_row(client, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LOGIN_RC", "1")
    r = client.post("/api/v2/settings/sub-agents/claude-code/accounts")
    job = _wait_job(client, r.json()["job_id"])
    assert job["status"] == "failed"
    assert [a["id"] for a in _entry(client)["accounts"]] == ["home"]
    # The folder stays unlisted on disk.
    assert os.path.isdir(tmp_path / "accounts" / "claude-code" / r.json()["account_id"])


def test_add_account_unverified_exit_0_keeps_an_unnamed_row(client, monkeypatch):
    monkeypatch.setenv("FAKE_LOGIN_WRITES", "0")
    r = client.post("/api/v2/settings/sub-agents/claude-code/accounts")
    job = _wait_job(client, r.json()["job_id"])
    assert job["status"] == "unverified"
    row = _entry(client)["accounts"][1]
    assert row["id"] == r.json()["account_id"]
    assert row["unverified"] is True and row["label"] is None and row["email"] is None


def test_sign_in_again_runs_in_that_rows_own_folder(client, fake_cli):
    b = _add_account(client.engine, signed_in=False)
    folder = client.engine.accounts_store.folder("claude-code", b)
    r = client.post(f"/api/v2/settings/sub-agents/claude-code/accounts/{b}/login")
    assert r.status_code == 200 and r.json()["account_id"] == b
    _wait_job(client, r.json()["job_id"])
    login = [c for c in fake_cli.calls() if c["argv"][:2] == ["auth", "login"]][-1]
    assert login["var"] == folder
    assert [a["id"] for a in _entry(client)["accounts"]] == ["home", b]
    assert client.post("/api/v2/settings/sub-agents/claude-code/accounts/nope/login").status_code == 404


def test_default_and_logout_of_an_added_account(client, fake_cli):
    b = _add_account(client.engine)
    folder = client.engine.accounts_store.folder("claude-code", b)
    r = client.post(f"/api/v2/settings/sub-agents/claude-code/accounts/{b}/default")
    assert r.json() == {"default": b}
    assert _entry(client)["accounts"][1]["is_default"] is True
    r = client.post(f"/api/v2/settings/sub-agents/claude-code/accounts/{b}/logout")
    assert r.status_code == 200 and r.json()["return_code"] == 0
    assert set(r.json()) == {"slug", "return_code", "stdout", "stderr"}
    logout = [c for c in fake_cli.calls() if c["argv"][:2] == ["auth", "logout"]][-1]
    assert logout["var"] == folder
    e = _entry(client)
    assert [a["id"] for a in e["accounts"]] == ["home"] and e["accounts"][0]["is_default"]
    assert os.path.isdir(folder)


def test_logout_home_keeps_the_row_and_the_default(client, fake_cli, home):
    b = _add_account(client.engine)
    r = client.post("/api/v2/settings/sub-agents/claude-code/accounts/home/logout")
    assert r.status_code == 200 and r.json()["return_code"] == 0
    logout = [c for c in fake_cli.calls() if c["argv"][:2] == ["auth", "logout"]][-1]
    assert logout["var"] is None and logout["home"] == str(home / ".claude")
    e = _entry(client)
    home_row = e["accounts"][0]
    assert home_row["id"] == "home" and home_row["signed_in"] is False
    assert home_row["is_default"] is True
    assert e["can_add_account"] is False
    assert [a["id"] for a in e["accounts"]] == ["home", b]


def test_logout_route_without_accounts_is_todays(client, fake_cli, home):
    r = client.post("/api/v2/settings/sub-agents/claude-code/logout")
    assert set(r.json()) == {"slug", "return_code", "stdout", "stderr"}
    logout = [c for c in fake_cli.calls() if c["argv"][:2] == ["auth", "logout"]][-1]
    assert logout["var"] is None
    assert not os.path.exists(os.path.join(os.environ["HOME"], ".orbital", "accounts"))


def test_patch_pin_and_account(client, tmp_path):
    pid = _project(client, tmp_path)
    b = _add_account(client.engine, signed_in=False)  # signed out: still accepted
    am = client.engine  # noqa: F841
    from agent_os.api.routes import agents_v2
    # A materialized session.
    sess = agents_v2._agent_manager
    sid = "s212"
    sessions_dir = os.path.join(str(tmp_path / "ws212"), "orbital", "sessions")
    os.makedirs(sessions_dir, exist_ok=True)
    s = Session.new(sid, str(tmp_path / "ws212"))
    s.append({"role": "user", "content": "hi", "source": "user"})
    sess._resolve_session_uuid_on_disk = lambda p, i: (sid, s._filepath)
    url = f"/api/v2/agents/{pid}/sessions/{sid}"
    assert client.patch(url, json={"account_id": b}).status_code == 422
    assert client.patch(url, json={"pinned_target": None, "account_id": b}).status_code == 422
    assert client.patch(url, json={"pinned_target": "claude-code",
                                   "account_id": "nope"}).status_code == 422
    r = client.patch(url, json={"pinned_target": "claude-code", "account_id": b})
    assert r.status_code == 200, r.text
    assert r.json()["account_id"] == b and r.json()["pinned_target"] == "claude-code"
    loaded = Session.load(s._filepath)
    assert loaded.pinned_target == "claude-code"
    assert loaded.sub_agent_accounts == {"claude-code": b}
    assert loaded.sub_agent_params == {}
    # The params GET returns exactly what the PATCH wrote (what a spawn uses).
    g = client.get(f"/api/v2/agents/{pid}/sessions/{sid}/sub-agent-params").json()
    assert g["accounts"] == {"claude-code": b}
    assert g["params"] == {}
    # The project's model picks never carry the account.
    project = client.get(f"/api/v2/projects/{pid}").json()
    assert "account" not in json.dumps(project.get("sub_agent_params") or {})


def test_params_get_without_a_second_account_has_no_accounts(client, tmp_path):
    pid = _project(client, tmp_path)
    g = client.get(f"/api/v2/agents/{pid}/sessions/sx/sub-agent-params").json()
    assert "accounts" not in g


def test_available_lists_accounts_with_signed_in_and_avoided(client, tmp_path):
    b = _add_account(client.engine)
    client.engine.probe_account("claude-code", b)
    _limit(quota_store.get_quota_store(), f"claude-code@{b}")
    avail = next(a for a in client.get("/api/v2/agents/available").json()
                 if a["slug"] == "claude-code")
    rows = {a["id"]: a for a in avail["accounts"]}
    assert rows[b]["signed_in"] is True and rows[b]["avoided"] is True
    assert rows["home"]["avoided"] is False and rows["home"]["is_default"] is True
    assert avail["ready"] is True


def test_quota_event_carries_the_account(client):
    quota_store.publish_codex_snapshot({"primary": {"usedPercent": 5, "windowDurationMins": 300}},
                                       key="codex@b9")
    ev = [e for e in client.events if e.get("type") == "agent.quota_updated"][-1]
    assert ev["agent"] == "codex" and ev["account"] == "b9"
    quota_store.publish_codex_snapshot({"primary": {"usedPercent": 6, "windowDurationMins": 300}})
    ev = [e for e in client.events if e.get("type") == "agent.quota_updated"][-1]
    assert ev["agent"] == "codex" and "account" not in ev


def test_feedback_bundle_carries_no_account_rows(client, monkeypatch):
    _add_account(client.engine, email="secret@example.com")
    from agent_os.api.routes import feedback
    entries = asyncio.run(feedback._sub_agent_status())
    assert "secret@example.com" not in json.dumps(entries)
    assert all("accounts" not in e for e in entries)


def test_diagnostic_bundle_sources_exclude_the_accounts_root(tmp_path):
    from agent_os.telemetry import diagnostic_bundle as bundle
    src = bundle.default_sources(tmp_path / "data")
    for p in (src.data_dir, src.daemon_log, src.stderr_log, src.hang_log):
        assert p is None or ".orbital/accounts" not in str(p).replace("\\", "/")


def test_telemetry_rollup_account_id_stays_none():
    src = open(os.path.join(os.path.dirname(agent_os.__file__), "telemetry", "rollup.py"),
               encoding="utf-8").read()
    assert '"account_id": None' in src
