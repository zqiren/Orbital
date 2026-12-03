# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

from abc import ABC, abstractmethod
from typing import Literal

from agent_os.platform.types import (
    CommandResult,
    FolderInfo,
    NetworkRules,
    PermissionResult,
    PlatformCapabilities,
    ProcessHandle,
    SetupResult,
)


class PlatformProvider(ABC):
    @abstractmethod
    async def setup(self) -> SetupResult: ...

    @abstractmethod
    async def teardown(self) -> SetupResult: ...

    @abstractmethod
    def is_setup_complete(self) -> bool: ...

    @abstractmethod
    def get_capabilities(self) -> PlatformCapabilities: ...

    @abstractmethod
    async def run_process(
        self,
        project_id: str,
        command: str,
        args: list[str],
        working_dir: str,
        extra_env: dict[str, str] | None = None,
        use_pty: bool = False,
    ) -> ProcessHandle: ...

    @abstractmethod
    async def run_command(
        self,
        project_id: str,
        command: str,
        args: list[str],
        working_dir: str,
        timeout_sec: int = 300,
        extra_env: dict[str, str] | None = None,
        # A session in a git worktree: the project folder (logs, grants).
        # Windows runs in ``working_dir``; nothing else here reads it.
        state_dir: str | None = None,
    ) -> CommandResult: ...

    @abstractmethod
    async def stop_process(self, project_id: str, timeout_sec: int = 10) -> bool:
        """Stop the agent process for a project. Returns True if process was running and stopped."""
        ...

    @abstractmethod
    def grant_folder_access(
        self,
        path: str,
        mode: Literal["read", "read_only", "read_write"],
        *,
        scope: str,
    ) -> PermissionResult:
        """Grant ``path`` at ``mode`` within the portal set keyed by ``scope``.

        ``scope`` is the owning workspace realpath. Portals are per-scope: a
        process's sandbox profile is built from its own working-directory scope
        ONLY, so a grant made under one project's scope never leaks into
        another's profile. ``mode`` ``"read"``/``"read_only"`` are synonyms for
        read-only. ``scope`` is keyword-only to force every call site to be
        explicit about which project the grant belongs to.
        """
        ...

    @abstractmethod
    def revoke_folder_access(self, path: str, *, scope: str) -> PermissionResult: ...

    @abstractmethod
    def get_available_folders(self) -> list[FolderInfo]: ...

    @abstractmethod
    def configure_network(self, project_id: str, rules: NetworkRules) -> None: ...

    async def clear_network(self, project_id: str) -> None:
        """Tear down the project's network restriction (spec 117 §3.5).

        Called when a project flips to safe mode OFF: drop any rules held for
        it and stop its allowlist proxy, so the next ``configure_network``
        starts from scratch when safe mode comes back. Default no-op for
        providers without a proxy.
        """
        return None

    def portal_paths_for_scope(self, scope: str) -> dict[str, str]:
        """Read-only view of the portals granted under ``scope`` (spec 117 D7).

        ``{path: "read" | "read_only" | "read_write"}`` for the owning
        workspace realpath ``scope`` — the same set ``run_command`` bakes into
        that scope's profile. Lets the daemon's read tools honour a folder the
        user granted through the access card. Default: nothing granted.
        """
        return {}

    def prevent_sleep(self, reason: str) -> object:
        """Prevent the system from sleeping. Returns a handle for allow_sleep()."""
        return None

    def allow_sleep(self, handle: object) -> None:
        """Re-allow system sleep. Pass the handle from prevent_sleep()."""
