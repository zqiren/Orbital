# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""MacOSPlatformProvider — Seatbelt-based process isolation for macOS."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Literal

from agent_os.agent.project_paths import ProjectPaths
from agent_os.platform.base import PlatformProvider
from agent_os.platform.proc_runner import run_foreground
from agent_os.platform.shared.network import NetworkProxy
from agent_os.platform.types import (
    CommandResult,
    DEFAULT_ALLOWLIST_DOMAINS,
    BlockedCallback,
    FolderInfo,
    NetworkRules,
    PermissionResult,
    PlatformCapabilities,
    ProcessHandle,
    SetupResult,
)
from agent_os.platform.macos.sandbox import generate_profile
from agent_os.utils.cloud_drives import library_drives

logger = logging.getLogger("agent_os.platform.macos.provider")


class MacOSPlatformProvider(PlatformProvider):
    """macOS platform provider using Seatbelt (sandbox-exec) for process isolation."""

    def __init__(self, on_network_blocked: BlockedCallback | None = None) -> None:
        self._processes: dict[str, tuple[ProcessHandle, subprocess.Popen]] = {}
        self._proxies: dict[str, NetworkProxy] = {}
        self._pending_rules: dict[str, NetworkRules] = {}
        # Portals are keyed by the OWNING WORKSPACE REALPATH (the "scope"), not a
        # single flat dict. ``run_process`` builds a profile from the working
        # directory's own scope ONLY, so a grant made under project A never
        # appears in project B's Seatbelt profile. See Spec 12 §2b (leak fix).
        self._portal_paths: dict[str, dict[str, str]] = {}
        self._on_network_blocked = on_network_blocked
        self._caffeinate_proc: subprocess.Popen | None = None
        self._app_nap_activity = None
        self._workspace_base = str(
            Path.home() / "Library" / "Application Support" / "Orbital" / "workspace"
        )

    # ------------------------------------------------------------------
    # Setup / teardown
    # ------------------------------------------------------------------

    async def setup(self) -> SetupResult:
        try:
            if not shutil.which("sandbox-exec"):
                return SetupResult(
                    success=False,
                    error="sandbox-exec not found — expected at /usr/bin/sandbox-exec",
                )
            os.makedirs(self._workspace_base, exist_ok=True)
            self._disable_app_nap()
            return SetupResult(success=True)
        except Exception as exc:
            logger.error("setup() failed: %s", exc)
            return SetupResult(success=False, error=str(exc))

    async def teardown(self) -> SetupResult:
        try:
            self._enable_app_nap()

            # Stop all proxies
            for project_id, proxy in list(self._proxies.items()):
                try:
                    await proxy.stop()
                except Exception:
                    logger.warning("Failed to stop proxy for project %s", project_id)
            self._proxies.clear()

            # Terminate all tracked processes
            for project_id, (handle, proc) in list(self._processes.items()):
                try:
                    for stream in (handle.stdin, handle.stdout, handle.stderr):
                        if stream and not getattr(stream, "closed", True):
                            try:
                                stream.close()
                            except Exception:
                                pass
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                except Exception:
                    logger.warning("Failed to terminate process for project %s", project_id)
            self._processes.clear()
            self._pending_rules.clear()

            return SetupResult(success=True)
        except Exception as exc:
            logger.error("teardown() failed: %s", exc)
            return SetupResult(success=False, error=str(exc))

    # ------------------------------------------------------------------
    # App Nap prevention
    # ------------------------------------------------------------------

    def _disable_app_nap(self):
        """Prevent macOS App Nap from throttling the daemon.

        App Nap aggressively throttles apps with no visible windows:
        timers deferred, network I/O deprioritized, CPU priority reduced.
        This uses Apple's NSProcessInfo API to declare latency-critical work.
        """
        if self._app_nap_activity is not None:
            return  # Already disabled

        try:
            from AppKit import NSProcessInfo

            # NSActivityUserInitiatedAllowingIdleSystemSleep = 0x00FFFFFF
            # Tells macOS this process is doing real work — do not throttle.
            self._app_nap_activity = (
                NSProcessInfo.processInfo()
                .beginActivityWithOptions_reason_(
                    0x00FFFFFF,
                    "Orbital daemon: maintaining agent connections and background tasks",
                )
            )
            logger.info("macOS App Nap disabled")
        except ImportError:
            logger.warning("AppKit not available — cannot disable App Nap")
        except Exception as e:
            logger.warning("Failed to disable App Nap: %s", e)

    def _enable_app_nap(self):
        """Re-enable App Nap (called during teardown)."""
        if self._app_nap_activity is None:
            return

        try:
            from AppKit import NSProcessInfo

            NSProcessInfo.processInfo().endActivity_(self._app_nap_activity)
            self._app_nap_activity = None
            logger.info("macOS App Nap re-enabled")
        except Exception as e:
            logger.warning("Failed to re-enable App Nap: %s", e)

    # ------------------------------------------------------------------
    # Capabilities
    # ------------------------------------------------------------------

    def is_setup_complete(self) -> bool:
        return shutil.which("sandbox-exec") is not None

    def get_capabilities(self) -> PlatformCapabilities:
        setup_complete = self.is_setup_complete()
        issues: list[str] = []
        if not setup_complete:
            issues.append("sandbox-exec not found")
        return PlatformCapabilities(
            platform="macos",
            isolation_method="seatbelt",
            setup_complete=setup_complete,
            setup_issues=issues,
            supports_network_restriction=True,
            supports_folder_access=True,
            sandbox_username=None,  # Seatbelt doesn't use a separate user
        )

    # ------------------------------------------------------------------
    # Process management
    # ------------------------------------------------------------------

    async def run_process(
        self,
        project_id: str,
        command: str,
        args: list[str],
        working_dir: str,
        extra_env: dict[str, str] | None = None,
        use_pty: bool = False,
    ) -> ProcessHandle:
        # Stop any existing process for this project
        if project_id in self._processes:
            await self.stop_process(project_id)

        # Ensure proxy is running for this project
        proxy = await self._ensure_proxy(project_id)

        # Generate Seatbelt profile — portals for THIS working dir's scope only.
        profile = generate_profile(
            workspace_path=working_dir,
            portal_paths=self._portals_for_working_dir(working_dir),
            network_proxy_port=proxy.port if proxy else None,
        )

        # Build environment with proxy settings
        env = os.environ.copy()
        if proxy:
            env["HTTP_PROXY"] = proxy.proxy_url
            env["HTTPS_PROXY"] = proxy.proxy_url
            env["NO_PROXY"] = "localhost,127.0.0.1"
        if extra_env:
            env.update(extra_env)

        cmd = ["sandbox-exec", "-p", profile, command] + args

        if use_pty:
            import pty

            master_fd, slave_fd = pty.openpty()
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=slave_fd,
                    stdout=slave_fd,
                    stderr=slave_fd,
                    cwd=working_dir,
                    env=env,
                )
            finally:
                os.close(slave_fd)

            stdout_stream: io.RawIOBase = os.fdopen(master_fd, "rb", buffering=0)  # type: ignore[assignment]
            stdin_stream: io.RawIOBase = os.fdopen(os.dup(master_fd), "wb", buffering=0)  # type: ignore[assignment]

            handle = ProcessHandle(
                pid=proc.pid,
                command=command,
                stdin=stdin_stream,
                stdout=stdout_stream,
                stderr=None,
                _native_handles={"is_alive": lambda: proc.poll() is None},
            )
        else:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=working_dir,
                env=env,
            )

            handle = ProcessHandle(
                pid=proc.pid,
                command=command,
                stdin=proc.stdin,
                stdout=proc.stdout,
                stderr=proc.stderr,
                _native_handles={"is_alive": lambda: proc.poll() is None},
            )

        self._processes[project_id] = (handle, proc)
        return handle

    async def run_command(
        self,
        project_id: str,
        command: str,
        args: list[str],
        working_dir: str,
        timeout_sec: int = 300,
        extra_env: dict[str, str] | None = None,
        state_dir: str | None = None,
    ) -> CommandResult:
        # Ensure proxy is running for this project
        proxy = await self._ensure_proxy(project_id)

        # Generate Seatbelt profile — portals for THIS working dir's scope only.
        # ``state_dir`` (a session working in a git worktree): the project
        # folder, whose own grant and portals stay in the profile and which
        # holds the run's log files; ``working_dir`` is where it runs.
        portals = self._portals_for_working_dir(state_dir or working_dir)
        if state_dir:
            portals = {**portals, **self._portal_paths.get(os.path.realpath(working_dir), {})}
        profile = generate_profile(
            workspace_path=working_dir,
            portal_paths=portals,
            network_proxy_port=proxy.port if proxy else None,
        )

        # Build environment with proxy settings
        env = os.environ.copy()
        if proxy:
            env["HTTP_PROXY"] = proxy.proxy_url
            env["HTTPS_PROXY"] = proxy.proxy_url
            env["NO_PROXY"] = "localhost,127.0.0.1"
        if extra_env:
            env.update(extra_env)

        cmd = ["sandbox-exec", "-p", profile, command] + args

        # Spec 134 A1: the runner that cannot hang — output to a file in the
        # workspace (the sandbox may write there), own process group, the
        # whole tree killed on timeout only, partial output kept, bounded
        # read-back. ``stdout`` carries the rendered head+tail, so the shell
        # tool's own 200-line cut is a no-op on it.
        paths = ProjectPaths(state_dir or working_dir)
        run = await asyncio.to_thread(
            run_foreground,
            cmd,
            cwd=working_dir,
            timeout=timeout_sec,
            env=env,
            log_dir=paths.tmp_dir,
            keep_dir=paths.shell_output_dir,
        )
        return CommandResult(
            exit_code=1 if run.timed_out else run.exit_code,
            stdout=run.output.render(run.log_path),
            stderr="",
            timed_out=run.timed_out,
        )

    async def stop_process(self, project_id: str, timeout_sec: int = 10) -> bool:
        entry = self._processes.pop(project_id, None)
        if entry is None:
            return False

        handle, proc = entry

        # Close I/O streams
        for stream in (handle.stdin, handle.stdout, handle.stderr):
            if stream and not getattr(stream, "closed", True):
                try:
                    stream.close()
                except Exception:
                    pass

        # SIGTERM → wait → SIGKILL
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                proc.kill()

        # Stop the project's proxy
        proxy = self._proxies.pop(project_id, None)
        if proxy is not None:
            try:
                await proxy.stop()
            except Exception:
                logger.warning("Failed to stop proxy for project %s", project_id)

        return True

    # ------------------------------------------------------------------
    # Folder access
    # ------------------------------------------------------------------

    def _portals_for_working_dir(self, working_dir: str) -> dict[str, str]:
        """Portal set baked into the Seatbelt profile for ``working_dir``.

        The working directory itself is always read_write; on top of that we
        add ONLY the portals granted under this scope (keyed by the working
        dir's realpath). No other scope's portals ever enter the profile.
        """
        scope_key = os.path.realpath(working_dir)
        own = self._portal_paths.get(scope_key, {})
        return {working_dir: "read_write", **own}

    def grant_folder_access(
        self,
        path: str,
        mode: Literal["read", "read_only", "read_write"],
        *,
        scope: str,
    ) -> PermissionResult:
        """Grant folder access by adding to the portal set for ``scope``.

        ``scope`` is the owning workspace realpath; the grant only appears in a
        profile whose working directory resolves to the same realpath. Changes
        take effect on next process launch — Seatbelt profiles are compiled at
        process creation time.
        """
        scope_key = os.path.realpath(scope)
        self._portal_paths.setdefault(scope_key, {})[path] = mode
        return PermissionResult(success=True, path=path)

    def portal_paths_for_scope(self, scope: str) -> dict[str, str]:
        """Spec 117 D7 — a copy of the portals granted under ``scope``."""
        return dict(self._portal_paths.get(os.path.realpath(scope), {}))

    def revoke_folder_access(self, path: str, *, scope: str) -> PermissionResult:
        """Revoke folder access by removing ``path`` from ``scope``'s portal set.

        Changes take effect on next process launch — Seatbelt profiles are
        immutable after launch. Revoking under one scope leaves the same path
        granted under any other scope untouched.
        """
        scope_key = os.path.realpath(scope)
        bucket = self._portal_paths.get(scope_key)
        if bucket is not None:
            bucket.pop(path, None)
            if not bucket:
                self._portal_paths.pop(scope_key, None)
        return PermissionResult(success=True, path=path)

    def get_available_folders(self) -> list[FolderInfo]:
        # TODO: Validate TCC from .app bundle context during packaging task
        home = str(Path.home())
        well_known = [
            ("Desktop", "Desktop"),
            ("Documents", "Documents"),
            ("Downloads", "Downloads"),
            *library_drives(home),
            ("Developer", "Developer"),
            ("Movies", "Movies"),
            ("Music", "Music"),
            ("Pictures", "Pictures"),
            ("Public", "Public"),
        ]
        return [
            FolderInfo(
                path=os.path.join(home, where),
                display_name=display,
                accessible=True,
            )
            for display, where in well_known
        ]

    # ------------------------------------------------------------------
    # Network
    # ------------------------------------------------------------------

    def configure_network(self, project_id: str, rules: NetworkRules) -> None:
        if project_id in self._proxies:
            self._proxies[project_id].set_rules(rules)
        # Store rules for deferred application when proxy starts
        self._pending_rules[project_id] = rules

    async def clear_network(self, project_id: str) -> None:
        """Spec 117 §3.5 — drop the project's rules and stop its proxy.

        The open shell path never calls ``run_command``, so no proxy is
        started again until safe mode comes back and a sandboxed command
        runs (``_ensure_proxy`` then applies whatever ``configure_network``
        set by then).
        """
        self._pending_rules.pop(project_id, None)
        proxy = self._proxies.pop(project_id, None)
        if proxy is not None:
            try:
                await proxy.stop()
            except Exception:
                logger.warning("Failed to stop proxy for project %s", project_id)

    # ------------------------------------------------------------------
    # Sleep prevention
    # ------------------------------------------------------------------

    def prevent_sleep(self, reason: str) -> object:
        """Prevent system sleep using caffeinate."""
        self._caffeinate_proc = subprocess.Popen(["caffeinate", "-di"])
        logger.info("Sleep prevention enabled: %s", reason)
        return self._caffeinate_proc

    def allow_sleep(self, handle: object) -> None:
        """Re-allow system sleep by terminating the caffeinate process."""
        if handle is not None and hasattr(handle, "terminate"):
            handle.terminate()
            logger.info("Sleep prevention disabled")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _ensure_proxy(self, project_id: str) -> NetworkProxy:
        """Ensure a proxy is running for the given project, creating one if needed."""
        if project_id not in self._proxies:
            proxy = NetworkProxy(
                project_id=project_id,
                on_blocked=self._on_network_blocked,
            )

            # Apply pending rules if any, otherwise use default allowlist
            if project_id in self._pending_rules:
                proxy.set_rules(self._pending_rules[project_id])
            else:
                proxy.set_rules(NetworkRules(
                    mode="allowlist",
                    domains=list(DEFAULT_ALLOWLIST_DOMAINS),
                ))

            await proxy.start()

            # Post-start re-check instead of a lock: two overlapping callers
            # (e.g. run_command + run_process, each on its own thread/loop)
            # can both pass the check above before either finishes starting.
            # A lock held across the await would risk deadlocking the main
            # loop if two main-loop coroutines ever raced it; this re-check
            # is safe everywhere because interleaving on a single loop only
            # happens at awaits, and across real threads the loser simply
            # stops its own redundant proxy instead of leaking it.
            existing = self._proxies.get(project_id)
            if existing is not None:
                await proxy.stop()
                return existing
            self._proxies[project_id] = proxy

        return self._proxies[project_id]
