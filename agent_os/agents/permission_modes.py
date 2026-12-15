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
from dataclasses import dataclass, field
from typing import Any, Iterable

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
    import sys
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


def codex_saved_default(home: str | None = None) -> str | None:
    """The Codex preset the user's own ``~/.codex/config.toml`` names
    (top-level approval_policy / sandbox_mode / approvals_reviewer), for the
    pill before a worker runs; None when it names none. The running worker
    asks Codex itself (``config/read``), which also sees project layers."""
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
    return codex_preset_of(data.get("approval_policy"), data.get("sandbox_mode"),
                           data.get("approvals_reviewer"))


def pill_entry(manifest, *, user_default: str | None = None,
               remembered: dict | None = None) -> dict | None:
    """What the composer pill needs about one agent before (or without) a
    live worker: ``{"modes": [...], "default": <mode a new worker starts
    in>}``, or None for an agent with no modes Orbital can name (Pi, or an
    ACP agent whose list it has not seen yet)."""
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
        default = codex_saved_default() or spec.unattended
    else:
        default = spec.unattended
    return {"modes": modes, "default": default if default in ids else (ids[0] if ids else None)}
