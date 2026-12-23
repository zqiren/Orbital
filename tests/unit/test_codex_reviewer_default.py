"""The pill's label for a Codex worker's first turn, by Codex version.

Codex 0.180.0 (openai/codex PR 68884) reviews approvals itself when the
user's config names no reviewer and the session is eligible: the pill then
says "Approve for me", not "Default" (asks you). Expected values were read
off ``thread/start`` of the real 0.179.0 and 0.180.0 binaries.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

import agent_os.agents.permission_modes as pm

NEW, OLD = "codex-cli 0.180.0", "codex-cli 0.179.0"
WS = 'sandbox_mode = "workspace-write"\n'
ASK = 'approval_policy = "on-request"\n'
NEVER = 'approval_policy = "never"\n'


def _url(url):
    return WS + f'openai_base_url = "{url}"\n'


# (config, trust of the folder, 0.180.0's preset, today's preset)
CASES = {
    "ws": (WS, None, "auto-review", "workspace"),
    "ws+on-request": (WS + ASK, None, "auto-review", "workspace"),
    "ws+never": (WS + NEVER, None, "workspace", "workspace"),
    "ws untrusted folder": (WS, "untrusted", "workspace", "workspace"),
    "ws trusted folder": (WS, "trusted", "auto-review", "workspace"),
    "on-request, no decision": (ASK, None, "read-only", "workspace"),
    "on-request, trusted": (ASK, "trusted", "auto-review", "workspace"),
    "on-request, untrusted": (ASK, "untrusted", "auto-review", "workspace"),
    "never, trusted": (NEVER, "trusted", "workspace", "workspace"),
    "reviewer user": (WS + 'approvals_reviewer = "user"\n', None, "workspace", "workspace"),
    "reviewer auto": (WS + 'approvals_reviewer = "auto_review"\n', None,
                      "auto-review", "auto-review"),
    "read-only": ('sandbox_mode = "read-only"\n', "trusted", "read-only", "read-only"),
    "on-failure": (WS + 'approval_policy = "on-failure"\n', None, "auto-review", "workspace"),
    "granular": ("approval_policy = { granular = { sandbox_approval = true, rules = true, "
                 "mcp_elicitations = true } }\n" + WS, None, "auto-review", "workspace"),
    "ollama": (WS + 'model_provider = "ollama"\n', None, "workspace", "workspace"),
    "custom provider": (
        WS + 'model_provider = "p"\n[model_providers.p]\nname = "p"\n'
        'base_url = "https://api.openai.com/v1"\n', None, "workspace", "workspace"),
    "custom url": (_url("https://example.test/v1"), None, "workspace", "workspace"),
    "http url": (_url("http://api.openai.com/v1"), None, "workspace", "workspace"),
    "other port": (_url("https://api.openai.com:8443/v1"), None, "workspace", "workspace"),
    "user in url": (_url("https://me@api.openai.com/v1"), None, "workspace", "workspace"),
    "lookalike host": (_url("https://evilchatgpt.com/v1"), None, "workspace", "workspace"),
    "eu url": (_url("https://eu.api.openai.com/v1"), None, "auto-review", "workspace"),
    "dot and port": (_url("https://api.openai.com.:443/v1"), None, "auto-review", "workspace"),
    "chatgpt url": (_url("https://chatgpt.com/backend-api/codex"), None,
                    "auto-review", "workspace"),
    "empty url": (_url(""), None, "auto-review", "workspace"),
    "guardian off": (WS + "[features]\nguardian_approval = false\n", None,
                     "workspace", "workspace"),
    "ws + :read-only": (WS + 'default_permissions = ":read-only"\n', None,
                        "read-only", "workspace"),
    "on-request + :workspace": (ASK + 'default_permissions = ":workspace"\n', None,
                                "auto-review", "workspace"),
    "full": ('sandbox_mode = "danger-full-access"\n', None, "full", "full"),
    # Codex refuses these configs, or they need its profile compiler: today's.
    "untrusted policy": (WS + 'approval_policy = "untrusted"\n', None, "workspace", "workspace"),
    "legacy profile": (WS + 'profile = "x"\n', None, "workspace", "workspace"),
    "own profile": (ASK + 'default_permissions = "mine"\n[permissions.mine]\n', None,
                    "workspace", "workspace"),
    "profiles, none selected": (ASK + '[permissions.mine]\nextends = ":workspace"\n', None,
                                "workspace", "workspace"),
}


@pytest.fixture
def codex_home(tmp_path, monkeypatch):
    home = tmp_path / "codex-home"
    home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setattr(pm.sys, "platform", "darwin")
    return home


def _trust(folder, level) -> str:
    return f"\n[projects.{json.dumps(str(folder))}]\n" + (
        f'trust_level = "{level}"\n' if level else "")


def _workspace(tmp_path, home, config, trust=None):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    (home / "config.toml").write_text(
        config + (_trust(ws, trust) if trust else ""), encoding="utf-8")
    return str(ws)


@pytest.mark.parametrize("name", CASES)
def test_the_label_is_what_that_codex_version_opens(name, tmp_path, codex_home):
    config, trust, new, today = CASES[name]
    ws = _workspace(tmp_path, codex_home, config, trust)
    assert pm.codex_saved_default(version=NEW, workspace=ws) == new
    for version in (OLD, "codex-cli 0.99.9", None, "", "unknown"):
        assert pm.codex_saved_default(version=version, workspace=ws) == today
    assert pm.codex_saved_default() == today


@pytest.mark.parametrize("version", ["0.180.1", "codex-cli 0.181.0", "1.0.0",
                                     "codex-cli 0.180.0-alpha.13"])
def test_later_versions_follow_the_new_rule(version, tmp_path, codex_home):
    ws = _workspace(tmp_path, codex_home, WS)
    assert pm.codex_saved_default(version=version, workspace=ws) == "auto-review"


def test_with_no_folder_only_an_explicit_sandbox_answers(tmp_path, codex_home):
    _workspace(tmp_path, codex_home, WS)
    assert pm.codex_saved_default(version=NEW) == "auto-review"
    _workspace(tmp_path, codex_home, ASK)
    assert pm.codex_saved_default(version=NEW) == "workspace"


@pytest.mark.parametrize("config", [
    ASK + "projects = 3\n", ASK + "[projects]\n", ASK, WS + "features = 3\n",
    WS + "openai_base_url = 3\n", WS + 'openai_base_url = "https://[x"\n',
    WS + 'openai_base_url = "https://api.openai.com:port/v1"\n',
    'sandbox_mode = 3\n', 'sandbox_mode = ["a"]\n', 'approval_policy = 3\n' + WS,
])
def test_an_odd_config_never_raises(config, tmp_path, codex_home):
    ws = _workspace(tmp_path, codex_home, config)
    for workspace in (ws, None, "", str(tmp_path / "gone"), "bad\0path"):
        assert pm.codex_saved_default(version=NEW, workspace=workspace) in pm.CODEX_PRESETS


def test_no_mode_in_the_config_is_still_none(tmp_path, codex_home):
    ws = _workspace(tmp_path, codex_home, 'model = "x"\n', "trusted")
    assert pm.codex_saved_default(version=NEW, workspace=ws) is None


def test_windows_without_a_sandbox_level_is_read_only(tmp_path, codex_home, monkeypatch):
    monkeypatch.setattr(pm.sys, "platform", "win32")
    for extra, want in (("", "read-only"), ('[windows]\nsandbox = "elevated"\n', "auto-review"),
                        ("[features]\nexperimental_windows_sandbox = true\n", "auto-review"),
                        ('default_permissions = ":workspace"\n', "auto-review")):
        ws = _workspace(tmp_path, codex_home, WS + extra)
        assert pm.codex_saved_default(version=NEW, workspace=ws) == want


# -- the folder's trust decision ---------------------------------------------

def _repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (repo / "sub").mkdir()
    return repo


def _worktree(tmp_path, repo):
    tree = tmp_path / "tree"
    meta = repo / ".git" / "worktrees" / "tree"
    meta.mkdir(parents=True)
    tree.mkdir()
    (tree / ".git").write_text(f"gitdir: {meta}\n")
    (meta / "gitdir").write_text(f"{tree / '.git'}\n")
    (meta / "commondir").write_text("../..\n")
    return tree


def _label(home, config, workspace):
    (home / "config.toml").write_text(config, encoding="utf-8")
    return pm.codex_saved_default(version=NEW, workspace=str(workspace))


def test_trust_is_the_folders_then_the_repositorys(tmp_path, codex_home):
    repo = _repo(tmp_path)
    trusted = ASK + _trust(repo, "trusted")
    assert _label(codex_home, trusted, repo) == "auto-review"
    assert _label(codex_home, trusted, repo / "sub") == "auto-review"
    # The folder's own entry wins, even one with no decision in it.
    assert _label(codex_home, trusted + _trust(repo / "sub", None), repo / "sub") == "read-only"
    # A parent that is not the repository root is not looked at.
    assert _label(codex_home, ASK + _trust(tmp_path, "trusted"), repo) == "read-only"


def test_a_worktree_has_its_main_checkouts_trust(tmp_path, codex_home):
    repo = _repo(tmp_path)
    tree = _worktree(tmp_path, repo)
    config = ASK + _trust(repo, "trusted")
    assert _label(codex_home, config, tree) == "auto-review"
    # A pointer the repository does not confirm gives no trust.
    (repo / ".git" / "worktrees" / "tree" / "gitdir").write_text(str(tmp_path / "x" / ".git"))
    assert _label(codex_home, config, tree) == "read-only"


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege on Windows")
def test_trust_is_found_through_a_symlinked_folder(tmp_path, codex_home):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    assert _label(codex_home, ASK + _trust(os.path.realpath(real), "trusted"),
                  tmp_path / "link") == "auto-review"


# -- the routes --------------------------------------------------------------

@pytest.fixture
def app_client(tmp_path, monkeypatch, codex_home):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    os.makedirs(tmp_path / "home", exist_ok=True)
    from fastapi.testclient import TestClient
    from agent_os.agents.setup_engine import SetupEngine
    from agent_os.api.app import create_app

    seen = SimpleNamespace(version=NEW)
    monkeypatch.setattr(SetupEngine, "cached_status", lambda self, slug: (
        SimpleNamespace(slug=slug, version=seen.version) if seen.version else None))
    client = TestClient(create_app(data_dir=str(tmp_path / "data")))
    return client, seen


def _open_project(client, tmp_path, home, config, trust=None):
    ws = _workspace(tmp_path, home, config, trust)
    r = client.post("/api/v2/projects", json={
        "name": "p", "workspace": ws, "model": "gpt-4", "api_key": "test-key"})
    assert r.status_code == 201, r.text
    pid = r.json()["project_id"]
    return (f"/api/v2/agents/{pid}/sub-agent-params",
            f"/api/v2/agents/{pid}/sessions/s1/sub-agent-params")


def test_the_params_routes_carry_the_folders_own_start_mode(app_client, tmp_path, codex_home):
    client, seen = app_client
    paths = _open_project(client, tmp_path, codex_home, ASK, "trusted")
    for path in paths:
        body = client.get(path).json()
        assert body["start_modes"] == {"codex": "auto-review"}
        assert body["params"] == {}  # never a pick
    for version in (OLD, None):
        seen.version = version
        for path in paths:
            assert "start_modes" not in client.get(path).json()


def test_no_start_mode_when_the_agent_wide_one_is_right(app_client, tmp_path, codex_home):
    client, _ = app_client
    for path in _open_project(client, tmp_path, codex_home, WS):
        assert "start_modes" not in client.get(path).json()


def test_the_users_own_pick_wins(app_client, tmp_path, codex_home):
    client, _ = app_client
    project, session = _open_project(client, tmp_path, codex_home, ASK, "trusted")
    r = client.patch(session, json={"slug": "codex", "mode": "read-only"})
    assert r.status_code == 200, r.text
    assert "start_modes" not in client.get(project).json()
    body = client.get(session).json()
    assert "start_modes" not in body
    assert body["params"]["codex"] == {"mode": "read-only"}


def test_the_settings_entry_uses_the_swept_version(codex_home, tmp_path, monkeypatch):
    from agent_os.agents.registry import AgentRegistry
    from agent_os.api.routes import settings as settings_routes
    import agent_os.agents as pkg
    monkeypatch.setattr(settings_routes, "_sub_agent_config_store", None)
    reg = AgentRegistry()
    reg.load_directory(os.path.join(os.path.dirname(pkg.__file__), "manifests"))
    _workspace(tmp_path, codex_home, WS)
    for version, want in ((NEW, "auto-review"), (OLD, "workspace"), (None, "workspace")):
        status = SimpleNamespace(slug="codex", version=version, binary_path=None)
        entry = settings_routes._permission_modes_entry(status, reg.get("codex"))
        assert entry["default"] == want
