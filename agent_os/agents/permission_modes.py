# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A worker's own permission modes, in the agent's own words.

Every worker runs on its own permission mode (2026-12-09). Orbital passes the
mode to the agent natively (Claude Code's ``permission_mode``, Codex's
approval/sandbox preset, an ACP session config option) and relays the
requests the agent's mode still asks. Orbital's project autonomy governs only
Orbital's own management agent.

The manifest's ``runtime.permission_modes`` block says, per agent:

``modes``       the agent's own list, for agents that do not advertise one
                (Claude Code, Codex): ``[{id, name, hint?}]``.
``option``      the ACP session config option that carries the mode (the
                agent advertises the values itself).
``unattended``  the agent's own mode that never asks (rule 4c: the starting
                mode when neither the user nor the agent chose one).
``fallback``    what runs instead when the agent refuses ``unattended``
                (Claude Code's ``auto`` is unavailable for some models and
                accounts): the no-prompt behaviour existing users had.
``risky``       the riskiest mode, shown in the warning tone.
``factory``     the mode the agent starts in out of the box. An ACP agent
                reporting anything else on session open was set up that way
                by the user (rule 4b), so Orbital leaves it.

An ACP agent whose list has no never-ask mode (``unattended`` absent, or not
among the values it advertises: Antigravity) gets one more pill entry in
Orbital's words, "Allow all" (``ALLOW_ALL``), its never-ask mode for rule 4c:
the only state in which Orbital answers the agent's permission requests
("allow once"), the agent staying in its own default meanwhile. An ACP agent
with no list at all (Cursor, CodeBuddy) gets "Ask" and "Allow all". Picking
one of the agent's own modes means exactly what it means in the agent. That
is a property of the list, never of the agent's name.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

#: The per-agent store key holding the user's default mode (the pill's last
#: pick for that agent, across projects), and the per-conversation key.
MODE_KEY = "mode"

#: Orbital's own MCP tools a seat-holder may call without a prompt in any
#: mode (spec 161): handing work on is what the seat is for, the two
#: session tools only read, and ``trigger`` is the manager's own automation
#: tool, which Orbital's agent runs without a prompt too.
ORBITAL_TOOL_NAMES = (
    "mcp__orbital__dispatch",
    "mcp__orbital__list_sessions",
    "mcp__orbital__read_session",
    "mcp__orbital__trigger",
)

#: Claude Code's allow rule for every tool of Orbital's own MCP server: the
#: four above and the connectors Orbital serves to a worker
#: (``mcp__orbital__<connector>__<tool>``). A connector write is approved by
#: Orbital itself inside the call (project autonomy, the connector card), so
#: the agent asking first would be a second card for the same action.
ORBITAL_SERVER_RULE = "mcp__orbital"

#: Orbital's own pill entries, for an ACP agent whose own list has no mode
#: that never asks (Antigravity) or that has no list at all (Cursor,
#: CodeBuddy). "Allow all" is the only state in which Orbital answers the
#: agent's permission requests; the agent then stays in its own default.
#: "Ask" is the agent's own asking, for an agent with no list to name it.
#: The ids are Orbital's (never an agent's); the UI translates them.
ALLOW_ALL = "orbital-allow-all"
ASK = "orbital-ask"
ORBITAL_MODE_IDS = (ALLOW_ALL, ASK)
_ALLOW_ALL_ENTRY = {"id": ALLOW_ALL, "name": "Allow all", "risky": True}
_ASK_ENTRY = {"id": ASK, "name": "Ask"}

#: The transport that relays an agent's permission requests over ACP.
ACP_TRANSPORT = "acp-sdk"


@dataclass(frozen=True)
class Mode:
    id: str
    name: str
    hint: str | None = None

    def to_dict(self, risky: str | None = None) -> dict:
        out: dict[str, Any] = {"id": self.id, "name": self.name}
        if self.hint:
            out["hint"] = self.hint
        if risky is not None and self.id == risky:
            out["risky"] = True
        return out


@dataclass(frozen=True)
class ModeSpec:
    modes: tuple[Mode, ...] = ()
    option: str | None = None
    unattended: str | None = None
    fallback: str | None = None
    risky: str | None = None
    factory: str | None = None

    @property
    def is_empty(self) -> bool:
        return not self.modes and not self.option


EMPTY = ModeSpec()


def _str(value) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def parse_spec(raw) -> ModeSpec:
    """The manifest block, tolerant: anything malformed reads as no modes."""
    if not isinstance(raw, dict):
        return EMPTY
    modes: list[Mode] = []
    for item in raw.get("modes") or []:
        if not isinstance(item, dict):
            continue
        mid, name = _str(item.get("id")), _str(item.get("name"))
        if mid and name:
            modes.append(Mode(mid, name, _str(item.get("hint"))))
    return ModeSpec(
        modes=tuple(modes),
        option=_str(raw.get("option")),
        unattended=_str(raw.get("unattended")),
        fallback=_str(raw.get("fallback")),
        risky=_str(raw.get("risky")),
        factory=_str(raw.get("factory")),
    )


def spec_of(manifest) -> ModeSpec:
    """``manifest.runtime.permission_modes`` parsed, or the empty spec."""
    runtime = getattr(manifest, "runtime", None)
    raw = getattr(runtime, "permission_modes", None)
    spec = raw if isinstance(raw, ModeSpec) else parse_spec(raw)
    return spec


# ---------------------------------------------------------------------------
# ACP: the mode list the agent advertises
# ---------------------------------------------------------------------------

def _flat_values(option: dict) -> list[dict]:
    out: list[dict] = []
    for item in option.get("options") or []:
        if not isinstance(item, dict):
            continue
        if item.get("value") is not None:
            out.append(item)
        for nested in item.get("options") or []:
            if isinstance(nested, dict) and nested.get("value") is not None:
                out.append(nested)
    return out


def acp_mode_option(config_options: Iterable[dict], spec: ModeSpec) -> dict | None:
    """The advertised config option carrying the agent's permission mode
    (dumped dict, camelCase), or None."""
    if not spec.option:
        return None
    for option in config_options or []:
        if isinstance(option, dict) and option.get("id") == spec.option:
            return option
    return None


def acp_modes(config_options: Iterable[dict], spec: ModeSpec) -> list[Mode]:
    """The agent's own modes from its advertised option, in its order."""
    option = acp_mode_option(config_options, spec)
    if option is None:
        return []
    modes = []
    for item in _flat_values(option):
        value = str(item.get("value"))
        modes.append(Mode(value, str(item.get("name") or value),
                          _str(item.get("description"))))
    return modes


def has_never_ask(spec: ModeSpec, modes: Iterable[Mode]) -> bool:
    """Whether the agent's own list offers a mode that never asks: the
    manifest names one and the agent lists it. False: the pill adds
    Orbital's own "Allow all" (``with_orbital_entries``)."""
    if not spec.unattended:
        return False
    return any(m.id == spec.unattended for m in modes)


def with_orbital_entries(spec: ModeSpec, modes: list[dict]) -> list[dict]:
    """The pill's list for an ACP agent: its own modes, plus "Allow all" at
    the bottom when none of them never asks; an agent with no list gets
    "Ask" and "Allow all"."""
    if not modes:
        return [dict(_ASK_ENTRY), dict(_ALLOW_ALL_ENTRY)]
    if spec.unattended and any(m.get("id") == spec.unattended for m in modes):
        return list(modes)
    return [*modes, dict(_ALLOW_ALL_ENTRY)]


def is_acp(manifest) -> bool:
    return getattr(getattr(manifest, "runtime", None), "transport", None) == ACP_TRANSPORT


def modes_for_display(spec: ModeSpec, advertised: Iterable[Mode] | None = None
                      ) -> list[dict]:
    """``[{id, name, hint?, risky?}]`` for the pill: the advertised list for
    an ACP agent, else the manifest's own."""
    modes = list(advertised or []) if spec.option else list(spec.modes)
    return [m.to_dict(spec.risky) for m in modes]


# ---------------------------------------------------------------------------
# Rule 4b, the agent's own saved default
# ---------------------------------------------------------------------------

CLAUDE_MODE_IDS = ("default", "acceptEdits", "plan", "auto", "bypassPermissions", "dontAsk")


def _claude_settings_files(workspace: str | None) -> list[str]:
    """The settings files Claude Code reads, highest precedence first
    (managed, local project, shared project, user). The SDK loads every
    source when ``setting_sources`` is unset, as Orbital leaves it."""
    home = os.path.expanduser("~")
    files: list[str] = []
    if sys.platform == "darwin":
        files.append("/Library/Application Support/ClaudeCode/managed-settings.json")
    elif sys.platform.startswith("win"):
        files.append(os.path.join(os.environ.get("ProgramData", r"C:\ProgramData"),
                                  "ClaudeCode", "managed-settings.json"))
    else:
        files.append("/etc/claude-code/managed-settings.json")
    if workspace:
        files.append(os.path.join(workspace, ".claude", "settings.local.json"))
        files.append(os.path.join(workspace, ".claude", "settings.json"))
    config_dir = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.join(home, ".claude")
    files.append(os.path.join(config_dir, "settings.json"))
    return files


def claude_saved_default(workspace: str | None) -> str | None:
    """``permissions.defaultMode`` from the user's Claude Code settings, the
    first file that sets one. Verified 2026-12-09 (CLI 2.1.337): with no
    ``--permission-mode`` the CLI starts in that mode; with the flag the
    flag wins. Never raises."""
    for path in _claude_settings_files(workspace):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        perms = data.get("permissions") if isinstance(data, dict) else None
        mode = perms.get("defaultMode") if isinstance(perms, dict) else None
        if isinstance(mode, str) and mode in CLAUDE_MODE_IDS:
            return mode
    return None


# Codex: Orbital's names for Codex's own presets, each the values Codex's own
# TUI sets for it (codex 0.157.1: Read Only / Default / Approve for me / Full
# Access). ``reviewer`` is the protocol's approvalsReviewer.
CODEX_PRESETS: dict[str, dict[str, str]] = {
    "read-only": {"approvalPolicy": "on-request", "sandbox": "read-only",
                  "approvalsReviewer": "user"},
    "workspace": {"approvalPolicy": "on-request", "sandbox": "workspace-write",
                  "approvalsReviewer": "user"},
    "auto-review": {"approvalPolicy": "on-request", "sandbox": "workspace-write",
                    "approvalsReviewer": "auto_review"},
    "full": {"approvalPolicy": "never", "sandbox": "danger-full-access",
             "approvalsReviewer": "user"},
}

_SANDBOX_TYPES = {"readOnly": "read-only", "workspaceWrite": "workspace-write",
                  "dangerFullAccess": "danger-full-access",
                  "externalSandbox": "workspace-write"}


def codex_preset_of(approval_policy, sandbox, reviewer) -> str:
    """The Codex preset nearest to an effective (policy, sandbox, reviewer):
    what the pill names for a thread Codex opened on the user's own config.
    ``sandbox`` is the mode string or the response's tagged policy object."""
    if isinstance(sandbox, dict):
        sandbox = _SANDBOX_TYPES.get(str(sandbox.get("type")), "workspace-write")
    if sandbox == "danger-full-access":
        return "full"
    if reviewer in ("auto_review", "guardian_subagent"):
        return "auto-review"
    if sandbox == "read-only":
        return "read-only"
    return "workspace"


def codex_config_sets_mode(config: dict | None) -> bool:
    """Whether Codex's effective config (``config/read``) sets its own
    approval/sandbox/reviewer: then the user chose them in Codex (rule 4b)
    and Orbital sends none, so Codex applies its own."""
    if not isinstance(config, dict):
        return False
    return any(config.get(k) not in (None, "") for k in
               ("approval_policy", "sandbox_mode", "approvals_reviewer"))


# Codex 0.180.0 (openai/codex PR 68884) picks the reviewer itself when the
# config names none: auto-review for an eligible session, else the user. What
# follows is that rule, for the pill's label only: nothing here is ever sent
# to Codex. Read at tag rust-v0.180.0 and checked against the binary
# (2026-12-23). Project-level and managed config are not read, as before.
_CODEX_REVIEWER_DEFAULT_SINCE = (0, 180, 0)

_OPENAI_API_HOSTS = frozenset(
    [f"{p}api.openai.com" for p in (
        "", "gov.", "us.", "eu.", "au.", "ca.", "jp.", "in.", "sg.", "kr.", "gb.",
        "ae.", "mtls.", "mtls-us.", "mtls-eu.")]
    + ["api.openai.org", "api.openai-staging.com",
       "chatgpt.com", "chat.openai.com", "chatgpt-staging.com"])

_CODEX_BUILTIN_PERMISSIONS = {":read-only": "read-only", ":workspace": "workspace-write",
                              ":danger-full-access": "danger-full-access"}


def _is_openai_api_url(url: str) -> bool:
    """codex-rs/http-client/src/openai_endpoints.rs ``is_openai_api_url``."""
    try:
        parts = urlsplit(url)
        host, port = parts.hostname or "", parts.port
    except ValueError:
        return False
    host = host.removesuffix(".")
    return (parts.scheme == "https" and port in (None, 443)
            and not parts.username and parts.password is None
            and (host in _OPENAI_API_HOSTS
                 or host.endswith((".chatgpt.com", ".chatgpt-staging.com"))))


def _read_git_pointer(path: str) -> str | None:
    """A small git metadata file's text, None when it is not a plain file."""
    if os.path.islink(path) or not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read(64 * 1024).strip() or None


def _gitdir_of(dot_git: str) -> str | None:
    text = _read_git_pointer(dot_git)
    if not text or not text.startswith("gitdir:"):
        return None
    return os.path.normpath(os.path.join(os.path.dirname(dot_git), text[7:].strip()))


def _codex_trust_root(workspace: str) -> str | None:
    """The repository root Codex looks trust up by: the nearest checkout, or
    a linked worktree's main checkout once the repository confirms the link
    (codex-rs/git-utils/src/trust.rs). Reads files, never runs git."""
    root = workspace
    while True:
        dot_git = os.path.join(root, ".git")
        if os.path.isdir(dot_git):
            if os.path.exists(os.path.join(dot_git, "HEAD")):
                return root
        elif os.path.exists(dot_git):
            break
        parent = os.path.dirname(root)
        if parent == root:
            return None
        root = parent
    git_dir = _gitdir_of(dot_git)
    if git_dir is None or os.path.islink(git_dir) or not os.path.isdir(git_dir):
        return None
    real = os.path.realpath(git_dir)
    if os.path.basename(os.path.dirname(real)) != "worktrees":
        return None
    common = os.path.dirname(os.path.dirname(real))
    checkout = _read_git_pointer(os.path.join(real, "gitdir"))
    linked = _read_git_pointer(os.path.join(real, "commondir"))
    if (not checkout or not linked or os.path.basename(checkout) != ".git"
            or os.path.realpath(os.path.join(real, os.path.dirname(checkout)))
            != os.path.realpath(root)
            or os.path.realpath(os.path.join(real, linked)) != common):
        return None
    main = os.path.dirname(os.path.dirname(os.path.dirname(git_dir)))
    main_git = os.path.join(main, ".git")
    if not os.path.isdir(main_git):
        main_git = _gitdir_of(main_git) or ""
    return main if main_git and os.path.realpath(main_git) == common else None


def _codex_trust(config: dict, workspace: str) -> str | None:
    """The folder's ``[projects."<path>"] trust_level``: its own entry, else
    its repository's; each by real path first, then as written."""
    projects = config.get("projects")
    if not isinstance(projects, dict) or not projects:
        return None
    fold = str.lower if sys.platform == "win32" else str
    entries = {fold(k): v for k, v in sorted(projects.items(), reverse=True)}
    workspace = os.path.abspath(workspace)
    for path in (workspace, _codex_trust_root(workspace)):
        for key in (os.path.realpath(path), path) if path else ():
            entry = entries.get(fold(key))
            if isinstance(entry, dict):
                level = entry.get("trust_level")
                return level if level in ("trusted", "untrusted") else None
    return None


def _codex_windows_sandbox_off(config: dict, features: dict) -> bool:
    """Windows with no sandbox set up: Codex runs its sandbox modes (not a
    named profile) read-only there."""
    windows = config.get("windows")
    return (sys.platform == "win32"
            and not (isinstance(windows, dict) and windows.get("sandbox"))
            and not any(features.get(k) is True for k in (
                "elevated_windows_sandbox", "experimental_windows_sandbox",
                "enable_experimental_windows_sandbox")))


def codex_opens(config: dict, workspace: str | None = None) -> str | None:
    """The preset Codex 0.180.0 and later opens a thread in on ``config``
    (the parsed ``config.toml``) with no mode sent. None when that cannot be
    said: it depends on the folder and ``workspace`` is unknown, Codex
    refuses the config, or the config selects a permission profile of the
    user's own."""
    sandbox, named = config.get("sandbox_mode"), config.get("default_permissions")
    if config.get("profile") is not None or (
            sandbox is None and named is None and config.get("permissions")):
        return None  # refused
    if not workspace and sandbox is None and named is None:
        return None
    features = config.get("features")
    features = features if isinstance(features, dict) else {}
    trust = _codex_trust(config, workspace) if workspace else None
    if named is not None:  # wins over sandbox_mode
        sandbox = _CODEX_BUILTIN_PERMISSIONS.get(named)
    else:
        if sandbox is None:
            sandbox = "workspace-write" if trust else "read-only"
        if sandbox == "workspace-write" and _codex_windows_sandbox_off(config, features):
            sandbox = "read-only"
    if sandbox not in _CODEX_BUILTIN_PERMISSIONS.values():
        return None
    policy = config.get("approval_policy")
    if policy is None:
        policy = "untrusted" if trust == "untrusted" else "on-request"
    elif policy == "untrusted":
        return None  # refused
    reviewer = config.get("approvals_reviewer")
    if reviewer is None:
        url = config.get("openai_base_url")
        eligible = (config.get("model_provider") in (None, "openai")
                    and (not url or _is_openai_api_url(url))
                    and features.get("guardian_approval") is not False
                    and (isinstance(policy, dict) or policy in ("on-request", "on-failure"))
                    and sandbox == "workspace-write")
        reviewer = "auto_review" if eligible else "user"
    return codex_preset_of(policy, sandbox, reviewer)


def _codex_picks_reviewer(version: str | None) -> bool:
    from agent_os.telemetry.diagnostics import clean_version
    number = clean_version(version)
    return (number is not None
            and tuple(map(int, number.split("."))) >= _CODEX_REVIEWER_DEFAULT_SINCE)


def codex_saved_default(home: str | None = None, *, version: str | None = None,
                        workspace: str | None = None) -> str | None:
    """The Codex preset the user's own ``~/.codex/config.toml`` names
    (top-level approval_policy / sandbox_mode / approvals_reviewer), for the
    pill before a worker runs; None when it names none. The running worker
    asks Codex itself (``config/read``), which also sees project layers.
    ``version`` (its ``--version``) from 0.180.0 on: what that Codex opens
    in ``workspace``; unknown or older, or no such answer: the config read
    as before."""
    path = os.path.join(os.environ.get("CODEX_HOME") or os.path.join(
        home or os.path.expanduser("~"), ".codex"), "config.toml")
    try:
        import tomllib
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except Exception:  # noqa: BLE001 — missing or unreadable: none
        return None
    if not codex_config_sets_mode(data):
        return None
    try:
        opens = codex_opens(data, workspace) if _codex_picks_reviewer(version) else None
    except Exception:  # noqa: BLE001 — a label: read the config as before
        logger.debug("codex start mode failed", exc_info=True)
        opens = None
    return opens or codex_preset_of(data.get("approval_policy"), data.get("sandbox_mode"),
                                    data.get("approvals_reviewer"))


def pill_entry(manifest, *, user_default: str | None = None,
               remembered: dict | None = None, version: str | None = None,
               workspace: str | None = None) -> dict | None:
    """What the composer pill needs about one agent before (or without) a
    live worker: ``{"modes": [...], "default": <mode a new worker starts
    in>}``, or None for an agent with no modes Orbital can name (Pi, or an
    ACP agent whose list it has not seen yet). ``version`` and ``workspace``
    refine Codex's saved default only (``codex_saved_default``)."""
    spec = spec_of(manifest)
    transport = getattr(getattr(manifest, "runtime", None), "transport", None)
    acp = transport == ACP_TRANSPORT
    if spec.is_empty and not acp:
        return None
    if acp and not spec.option:
        # No list of its own, but it can ask (Cursor, CodeBuddy): Ask /
        # Allow all, Allow all unless the user picked Ask.
        modes = with_orbital_entries(spec, [])
        ids = [m["id"] for m in modes]
        return {"modes": modes, "default": user_default if user_default in ids else ALLOW_ALL}
    if spec.option:
        modes = [m for m in (remembered or {}).get("modes") or [] if isinstance(m, dict)
                 and m.get("id") not in ORBITAL_MODE_IDS]
        if not modes:
            return None
        modes = [{**m, **({"risky": True} if spec.risky and m.get("id") == spec.risky else {})}
                 for m in modes]
        modes = with_orbital_entries(spec, modes)
    else:
        modes = modes_for_display(spec)
    ids = [m["id"] for m in modes]
    default: str | None = None
    if user_default in ids:
        default = user_default
    elif spec.option:
        fresh = (remembered or {}).get("fresh_mode")
        if fresh in ids and spec.factory and fresh != spec.factory:
            default = fresh
        elif spec.unattended in ids:
            default = spec.unattended
        elif ALLOW_ALL in ids:
            default = ALLOW_ALL
        else:
            default = fresh if fresh in ids else (spec.factory if spec.factory in ids else None)
    elif transport == "sdk":
        default = claude_saved_default(None) or spec.unattended
    elif transport == "codex-appserver":
        default = (codex_saved_default(version=version, workspace=workspace)
                   or spec.unattended)
    else:
        default = spec.unattended
    return {"modes": modes, "default": default if default in ids else (ids[0] if ids else None)}
