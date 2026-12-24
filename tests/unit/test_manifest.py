# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Unit tests for agent manifest schema, loader, and registry.

Tests cover: ManifestLoader (load, validate), AgentRegistry (load_directory,
get, list_all, list_by_adapter, get_for_routing), and seed manifests.
"""

import os

import pytest

# Path to the seed manifests directory
_MANIFESTS_DIR = os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir,
    "agent_os", "agents", "manifests",
)
_MANIFESTS_DIR = os.path.normpath(_MANIFESTS_DIR)


# ---------------------------------------------------------------------------
# ManifestLoader tests
# ---------------------------------------------------------------------------


class TestManifestLoader:

    def test_load_valid_manifest(self):
        from agent_os.agents.manifest import ManifestLoader

        path = os.path.join(_MANIFESTS_DIR, "claude_code.yaml")
        m = ManifestLoader.load(path)

        assert m.name == "Claude Code"
        assert m.slug == "claude-code"
        assert m.manifest_version == "1"
        assert m.author == "anthropic"
        assert m.version == "1.0.0"
        assert m.description == "Anthropic's autonomous coding agent"

        # Runtime
        assert m.runtime.adapter == "cli"
        assert m.runtime.command == "claude"
        assert m.runtime.args == ["--output-format", "stream-json", "--verbose"]
        assert m.runtime.transport == "sdk"
        assert m.runtime.mode == "pipe"
        assert m.runtime.prompt_flag == "-p"
        assert m.runtime.resume_flag == "--resume"
        assert len(m.runtime.approval_patterns) == 2
        assert len(m.runtime.activity_patterns) == 3

        # Setup
        assert len(m.setup.dependencies) == 1
        assert m.setup.dependencies[0].name == "Node.js"
        assert m.setup.dependencies[0].min_version == "18.0.0"
        assert "windows" in m.setup.auto_detect
        assert "macos" in m.setup.auto_detect
        assert "linux" in m.setup.auto_detect
        assert m.setup.install_command == "npm install -g @anthropic-ai/claude-code"
        assert m.setup.check_command == "claude --version"

        # Capabilities
        assert "debugging" in m.capabilities.skills
        assert "code_generation" in m.capabilities.skills
        assert ".py" in m.capabilities.file_extensions
        assert m.capabilities.routing_hint != ""
        assert m.capabilities.needs_shell is True
        assert m.capabilities.needs_network is True

        # Permissions
        assert "api.anthropic.com" in m.permissions.network_domains
        assert m.permissions.shell is True
        assert m.permissions.workspace_access == "read_write"

    def test_load_built_in_manifest(self):
        from agent_os.agents.manifest import ManifestLoader

        path = os.path.join(_MANIFESTS_DIR, "built_in.yaml")
        m = ManifestLoader.load(path)

        assert m.slug == "built-in"
        assert m.name == "Orbital Assistant"
        assert m.runtime.adapter == "built_in"
        assert m.runtime.command is None
        assert "research" in m.capabilities.skills
        assert "document_generation" in m.capabilities.skills
        assert m.permissions.shell is True

    def test_validate_missing_required(self):
        from agent_os.agents.manifest import ManifestLoader

        data = {
            "manifest_version": "1",
            "name": "Test",
            # slug missing
            "description": "test",
            "author": "test",
            "version": "1.0.0",
            "runtime": {"adapter": "cli"},
        }
        errors = ManifestLoader.validate(data)
        assert any("slug" in e for e in errors)

    def test_validate_bad_slug(self):
        from agent_os.agents.manifest import ManifestLoader

        data = {
            "manifest_version": "1",
            "name": "Test",
            "slug": "claude code",  # spaces not allowed
            "description": "test",
            "author": "test",
            "version": "1.0.0",
            "runtime": {"adapter": "cli"},
        }
        errors = ManifestLoader.validate(data)
        assert any("slug" in e.lower() for e in errors)

    def test_validate_unknown_adapter(self):
        from agent_os.agents.manifest import ManifestLoader

        data = {
            "manifest_version": "1",
            "name": "Test",
            "slug": "test-agent",
            "description": "test",
            "author": "test",
            "version": "1.0.0",
            "runtime": {"adapter": "foobar"},
        }
        errors = ManifestLoader.validate(data)
        assert any("adapter" in e.lower() for e in errors)

    def test_load_all_seed_manifests(self):
        """Load every .yaml in the manifests directory and validate schema,
        unique slugs, non-empty command for CLI adapters, and auto_detect paths."""
        import glob

        from agent_os.agents.manifest import ManifestLoader

        yaml_files = sorted(glob.glob(os.path.join(_MANIFESTS_DIR, "*.yaml")))
        assert len(yaml_files) >= 4, (
            f"Expected at least 4 seed manifests, found {len(yaml_files)}"
        )

        slugs_seen = set()
        for path in yaml_files:
            m = ManifestLoader.load(path)

            # Valid schema (load would have raised ManifestError otherwise)
            assert m.manifest_version == "1"
            assert m.slug
            assert m.name

            # Unique slugs
            assert m.slug not in slugs_seen, (
                f"Duplicate slug '{m.slug}' in {path}"
            )
            slugs_seen.add(m.slug)

            # CLI adapters must have a non-empty command
            if m.runtime.adapter == "cli":
                assert m.runtime.command, (
                    f"CLI manifest '{m.slug}' missing runtime.command"
                )

                # CLI adapters must have auto_detect paths for all 3 OS —
                # unless the manifest declares an orbital_install platform
                # gate, in which case the unlisted OSes are deliberately
                # unsupported and an auto_detect entry for them would be a
                # support claim we cannot back (dsh on Windows: the npm .bin
                # shim story is untested there).
                platforms = m.setup.orbital_install.platforms
                for os_name in ("windows", "macos", "linux"):
                    if platforms and os_name not in platforms:
                        continue
                    # A desktop app that ships the CLI is a discovery
                    # route of its own; otherwise auto_detect must say
                    # where the CLI lands on this OS.
                    if any(os_name in app.platforms for app in m.setup.desktop_apps):
                        continue
                    assert os_name in m.setup.auto_detect, (
                        f"CLI manifest '{m.slug}' missing auto_detect.{os_name}"
                    )
                    assert len(m.setup.auto_detect[os_name]) >= 1, (
                        f"CLI manifest '{m.slug}' has empty auto_detect.{os_name}"
                    )

    def test_load_nonexistent_file(self):
        from agent_os.agents.manifest import ManifestError, ManifestLoader

        with pytest.raises(ManifestError, match="not found"):
            ManifestLoader.load("/nonexistent/path/manifest.yaml")

    def test_validate_bad_version(self):
        from agent_os.agents.manifest import ManifestLoader

        data = {
            "manifest_version": "1",
            "name": "Test",
            "slug": "test-agent",
            "description": "test",
            "author": "test",
            "version": "not-a-version",
            "runtime": {"adapter": "cli"},
        }
        errors = ManifestLoader.validate(data)
        assert any("version" in e.lower() for e in errors)


# ---------------------------------------------------------------------------
# AgentRegistry tests
# ---------------------------------------------------------------------------


class TestAgentRegistry:

    def test_registry_load_directory(self):
        from agent_os.agents.registry import AgentRegistry

        registry = AgentRegistry()
        registry.load_directory(_MANIFESTS_DIR)

        all_manifests = registry.list_all()
        assert len(all_manifests) >= 2

    def test_registry_get_by_slug(self):
        from agent_os.agents.registry import AgentRegistry

        registry = AgentRegistry()
        registry.load_directory(_MANIFESTS_DIR)

        m = registry.get("claude-code")
        assert m is not None
        assert m.name == "Claude Code"
        assert m.runtime.adapter == "cli"

    def test_registry_get_nonexistent(self):
        from agent_os.agents.registry import AgentRegistry

        registry = AgentRegistry()
        registry.load_directory(_MANIFESTS_DIR)

        assert registry.get("foobar") is None

    def test_registry_list_by_adapter(self):
        from agent_os.agents.registry import AgentRegistry

        registry = AgentRegistry()
        registry.load_directory(_MANIFESTS_DIR)

        cli_agents = registry.list_by_adapter("cli")
        assert len(cli_agents) >= 1
        cli_slugs = [a.slug for a in cli_agents]
        assert "claude-code" in cli_slugs

        builtin_agents = registry.list_by_adapter("built_in")
        assert len(builtin_agents) == 1
        assert builtin_agents[0].slug == "built-in"

        api_agents = registry.list_by_adapter("api")
        assert len(api_agents) == 0

    def test_registry_get_for_routing(self):
        from agent_os.agents.registry import AgentRegistry

        registry = AgentRegistry()
        registry.load_directory(_MANIFESTS_DIR)

        debugging = registry.get_for_routing("debugging")
        assert len(debugging) >= 1
        debugging_slugs = [a.slug for a in debugging]
        assert "claude-code" in debugging_slugs

        research = registry.get_for_routing("research")
        assert len(research) >= 1
        research_slugs = [a.slug for a in research]
        assert "built-in" in research_slugs

        # Nonexistent skill
        assert len(registry.get_for_routing("teleportation")) == 0

    def test_registry_register_overwrites(self):
        from agent_os.agents.manifest import AgentManifest, ManifestRuntime
        from agent_os.agents.registry import AgentRegistry

        registry = AgentRegistry()
        m1 = AgentManifest(
            manifest_version="1", name="Agent V1", slug="test",
            description="v1", author="test", version="1.0.0",
            runtime=ManifestRuntime(adapter="cli"),
        )
        m2 = AgentManifest(
            manifest_version="1", name="Agent V2", slug="test",
            description="v2", author="test", version="2.0.0",
            runtime=ManifestRuntime(adapter="cli"),
        )
        registry.register(m1)
        assert registry.get("test").name == "Agent V1"
        registry.register(m2)
        assert registry.get("test").name == "Agent V2"
        assert len(registry.list_all()) == 1

    def test_registry_load_nonexistent_directory(self):
        from agent_os.agents.registry import AgentRegistry

        registry = AgentRegistry()
        # Should not raise, just warn
        registry.load_directory("/nonexistent/directory")
        assert len(registry.list_all()) == 0


class TestCodeBuddyManifest:
    """Tencent CodeBuddy rides the acp-sdk transport with an Orbital-held API
    key (no CLI credential store to delegate to) — the cursor/dsh shape."""

    def _load(self):
        from agent_os.agents.manifest import ManifestLoader
        return ManifestLoader.load(os.path.join(_MANIFESTS_DIR, "codebuddy.yaml"))

    def test_runtime_is_acp_over_stdio(self):
        m = self._load()
        assert m.slug == "codebuddy"
        assert m.runtime.adapter == "cli"
        assert m.runtime.command == "codebuddy"
        assert m.runtime.transport == "acp-sdk"
        assert m.runtime.args == ["--acp"]
        assert m.runtime.interactive is False

    def test_credentials_are_env_injected_secrets(self):
        # Both must carry env_var: SetupEngine silently drops a credential
        # without one, and CodeBuddy reads exactly these two names.
        m = self._load()
        creds = {c.key: c for c in m.setup.credentials}
        assert creds["CODEBUDDY_API_KEY"].required is True
        assert creds["CODEBUDDY_API_KEY"].env_var == "CODEBUDDY_API_KEY"
        assert creds["CODEBUDDY_API_KEY"].type == "secret"
        assert creds["CODEBUDDY_INTERNET_ENVIRONMENT"].required is False
        assert creds["CODEBUDDY_INTERNET_ENVIRONMENT"].env_var == "CODEBUDDY_INTERNET_ENVIRONMENT"

    def test_install_and_detection(self):
        m = self._load()
        assert m.setup.install_command == "npm install -g @tencent-ai/codebuddy-code"
        assert m.setup.check_command == "codebuddy --version"
        assert m.permissions.network_domains == []


class TestKimiCodeManifest:
    """Moonshot Kimi Code rides the acp-sdk transport (`kimi acp`) with the
    CLI's own OAuth login, probed through `kimi provider list --json`."""

    def _load(self):
        from agent_os.agents.manifest import ManifestLoader
        return ManifestLoader.load(os.path.join(_MANIFESTS_DIR, "kimi-code.yaml"))

    def test_runtime_is_acp_over_stdio(self):
        m = self._load()
        assert m.slug == "kimi-code"
        assert m.runtime.adapter == "cli"
        assert m.runtime.command == "kimi"
        assert m.runtime.transport == "acp-sdk"
        assert m.runtime.args == ["acp"]
        assert m.runtime.interactive is False

    def test_oauth_probe_reads_the_managed_provider(self):
        # Logged in, `kimi provider list --json` carries the OAuth-managed
        # provider; logged out it prints {"providers": {}}. The dotted
        # check_field walks into it (see setup_engine._json_field).
        m = self._load()
        (cred,) = m.setup.credentials
        assert cred.type == "oauth_cli"
        assert cred.required is True
        assert cred.check_command == "kimi provider list --json"
        assert cred.check_field == "providers.managed:kimi-code.type"
        assert cred.check_value == "kimi"
        assert cred.setup_command == "kimi login"

    def test_install_and_detection(self):
        m = self._load()
        assert m.setup.install_command == "npm install -g @moonshot-ai/kimi-code"
        assert m.setup.check_command == "kimi --version"
        assert m.setup.dependencies[0].min_version == "22.19.0"
        assert m.permissions.network_domains == []


class TestMiniMaxCodeManifest:
    """MiniMax Code rides the acp-sdk transport (`mcode acp`). Its OAuth login
    has no status probe, so the credential deliberately carries no
    check_command (SetupEngine reports "unknown") and no setup_command."""

    def _load(self):
        from agent_os.agents.manifest import ManifestLoader
        return ManifestLoader.load(os.path.join(_MANIFESTS_DIR, "minimax-code.yaml"))

    def test_runtime_is_acp_over_stdio(self):
        m = self._load()
        assert m.slug == "minimax-code"
        assert m.runtime.adapter == "cli"
        assert m.runtime.command == "mcode"
        assert m.runtime.transport == "acp-sdk"
        assert m.runtime.args == ["acp"]
        assert m.runtime.interactive is False

    def test_oauth_credential_has_no_probe_and_no_login_button(self):
        m = self._load()
        (cred,) = m.setup.credentials
        assert cred.type == "oauth_cli"
        assert cred.required is True
        assert cred.check_command == ""
        assert cred.setup_command == ""

    def test_install_and_detection(self):
        m = self._load()
        assert m.setup.install_command.startswith("npm install -g @minimax-ai/code@latest")
        assert "--allow-scripts=@minimax-ai/code,better-sqlite3" in m.setup.install_command
        assert m.setup.check_command == "mcode --version"
        assert m.setup.dependencies[0].min_version == "22.19.0"
        assert "$HOME/.minimax-code/bin/mcode" in m.setup.auto_detect["macos"]
        assert m.permissions.network_domains == []


class TestOpenCodeManifest:
    """OpenCode 2.x rides the acp-sdk transport (`opencode acp`). Signed out it
    still opens sessions on its free models, so no credential gates it."""

    def _load(self):
        from agent_os.agents.manifest import ManifestLoader
        return ManifestLoader.load(os.path.join(_MANIFESTS_DIR, "opencode.yaml"))

    def test_runtime_is_acp_over_stdio(self):
        m = self._load()
        assert m.slug == "opencode"
        assert m.listed is True
        assert m.runtime.adapter == "cli"
        assert m.runtime.command == "opencode"
        assert m.runtime.transport == "acp-sdk"
        assert m.runtime.args == ["acp"]
        assert m.runtime.interactive is False

    def test_no_credential_gates_it(self):
        assert self._load().setup.credentials == []

    def test_install_and_detection(self):
        m = self._load()
        assert m.setup.install_command == "npm install -g @opencode/cli"
        assert m.setup.check_command == "opencode --version"
        # A native binary: Node is only npm's, so it is not a dependency.
        assert m.setup.dependencies == []
        assert "/opt/homebrew/bin/opencode" in m.setup.auto_detect["macos"]
        assert "$HOME/.opencode/bin/opencode" in m.setup.auto_detect["macos"]
        assert m.permissions.network_domains == []


class TestCopilotCliManifest:
    """GitHub Copilot CLI rides the acp-sdk transport (`copilot --acp`). Its
    login has no status probe (the token is in the Keychain, or gh's), so the
    credential carries no check_command (SetupEngine reports "unknown")."""

    def _load(self):
        from agent_os.agents.manifest import ManifestLoader
        return ManifestLoader.load(os.path.join(_MANIFESTS_DIR, "copilot-cli.yaml"))

    def test_runtime_is_acp_over_stdio_and_listed(self):
        m = self._load()
        assert m.slug == "copilot-cli"
        assert m.listed is True
        assert m.runtime.adapter == "cli"
        assert m.runtime.command == "copilot"
        assert m.runtime.transport == "acp-sdk"
        assert m.runtime.args == ["--acp"]
        assert m.runtime.interactive is False
        # The terminal-scraping patterns of the PTY manifest are gone.
        assert m.runtime.approval_patterns == []
        assert m.runtime.activity_patterns == []

    def test_oauth_credential_is_asked_over_acp(self):
        m = self._load()
        (cred,) = m.setup.credentials
        assert cred.type == "oauth_cli"
        assert cred.required is True
        assert cred.check_command == ""
        # 1224: no status command exists, so the ACP server is asked, and a
        # signed-out Copilot offers Login.
        assert cred.session_check == "session/load"
        assert cred.setup_command == "copilot login"

    def test_install_and_detection(self):
        m = self._load()
        assert m.setup.install_command == "npm install -g @github/copilot"
        assert m.setup.check_command == "copilot --version"
        assert "/opt/homebrew/bin/copilot" in m.setup.auto_detect["macos"]
        assert m.permissions.network_domains == []


# Batch 1203: the nine integrations shipped as betas (the owner's call): each
# rides the acp-sdk transport, is listed, and tags its name "Beta". The launch
# lines are the official ACP registry's (Orca's for the two it lacks).
BETA_ACP_AGENTS = {
    "auggie": ("auggie", ["--acp"]),
    "cline": ("cline", ["--acp"]),
    "devin": ("devin", ["acp"]),
    "droid": ("droid", ["exec", "--output-format", "acp-daemon"]),
    "goose": ("goose", ["acp"]),
    "grok": ("grok", ["agent", "stdio"]),
    "kiro": ("kiro-cli", ["acp"]),
    "omp": ("omp", ["acp"]),
    "qwen-code": ("qwen", ["--acp", "--experimental-skills"]),
}


class TestBetaAcpAgents:

    def _registry(self):
        from agent_os.agents.registry import AgentRegistry
        registry = AgentRegistry()
        registry.load_directory(_MANIFESTS_DIR)
        return registry

    @pytest.mark.parametrize("slug", sorted(BETA_ACP_AGENTS))
    def test_parses_as_a_listed_beta_acp_agent(self, slug):
        from agent_os.agents.manifest import ManifestLoader
        path = os.path.join(_MANIFESTS_DIR, f"{slug}.yaml")
        m = ManifestLoader.load(path)
        command, args = BETA_ACP_AGENTS[slug]
        assert m.slug == slug
        assert m.beta is True
        assert m.listed is True
        assert m.runtime.adapter == "cli"
        assert m.runtime.transport == "acp-sdk"
        assert m.runtime.interactive is False
        assert m.runtime.command == command
        assert m.runtime.args == args
        assert m.setup.check_command.startswith(command + " ")
        # Sign-in is never probed (no flow was verified), so SetupEngine says
        # "unknown" instead of claiming a login it cannot see.
        for cred in m.setup.credentials:
            assert cred.type == "oauth_cli"
            assert cred.check_command == ""
            assert cred.setup_command == ""
        assert m.permissions.network_domains == []

    def test_exactly_the_nine_are_beta(self):
        beta = {m.slug for m in self._registry().list_all() if m.beta}
        assert beta == set(BETA_ACP_AGENTS)

    def test_older_agents_and_opencode_and_copilot_are_not_beta(self):
        registry = self._registry()
        for slug in ("claude-code", "codex", "cursor", "pi", "dsh",
                     "kimi-code", "minimax-code", "antigravity", "codebuddy",
                     "opencode", "copilot-cli"):
            m = registry.get(slug)
            assert m is not None, slug
            assert m.beta is False, slug

    def test_beta_reads_only_a_literal_true(self):
        from agent_os.agents.manifest import ManifestLoader
        base = {"manifest_version": "1", "name": "X", "slug": "x",
                "description": "", "author": "a", "version": "1.0.0",
                "runtime": {"adapter": "cli", "command": "x"}}
        assert ManifestLoader._build(base).beta is False
        assert ManifestLoader._build({**base, "beta": True}).beta is True
        assert ManifestLoader._build({**base, "beta": "yes"}).beta is False

    def test_omp_declares_no_install_command(self):
        # None was confirmed, so the card offers no Install button for it.
        m = self._registry().get("omp")
        assert not m.setup.install_command
