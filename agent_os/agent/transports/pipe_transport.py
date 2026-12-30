# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pipe-mode transport: spawn subprocess per message, capture output."""
import asyncio
import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass, field

from agent_os.agent.transports.base import AgentTransport, TransportEvent
from agent_os.utils.subprocess_flags import win_no_window_flags

logger = logging.getLogger(__name__)


@dataclass
class PipeTransportConfig:
    prompt_flag: str = "-p"
    resume_flag: str = "--resume"
    session_id_pattern: str = ""
    output_format_args: list[str] = field(default_factory=list)
    # The CLI's flag that adds a readable directory (Claude Code's
    # ``--add-dir``). Empty: the CLI has none and attached files get no flag.
    add_dir_flag: str = ""


CLAUDE_CODE_PIPE_CONFIG = PipeTransportConfig(
    prompt_flag="-p",
    resume_flag="--resume",
    session_id_pattern=r'"session_id":\s*"([^"]+)"',
    output_format_args=["--output-format", "stream-json", "--verbose"],
    add_dir_flag="--add-dir",
)


class PipeTransport(AgentTransport):
    """Pipe transport: spawn process per message, capture stdout."""

    def __init__(self, config: PipeTransportConfig | None = None):
        self._config = config or PipeTransportConfig()
        self._command: str = ""
        self._args: list[str] = []
        self._workspace: str = ""
        self._env: dict | None = None
        self._session_id: str | None = None
        self._running: bool = False

    async def start(self, command: str, args: list[str], workspace: str, env: dict | None = None) -> None:
        self._command = command
        self._args = list(args)
        self._workspace = workspace
        self._env = env

    def _attached_dir_args(self) -> list[str]:
        """``--add-dir <folder>`` for each folder holding an attached file.

        ``claude -p`` has no permission prompt to answer, so a read outside
        its cwd is refused; ``--add-dir`` takes directories only, so the
        attached file's folder is added. In the default permission mode that
        grants reads there, not edits. One process per message, so each send
        carries the grants current at that moment.
        """
        flag = self._config.add_dir_flag
        if not flag:
            return []
        dirs = sorted({os.path.dirname(p) for p in self.granted_read_paths()})
        out: list[str] = []
        for d in dirs:
            out.extend([flag, d])
        return out

    async def send(self, message: str) -> str | None:
        args = list(self._args)
        if self._config.prompt_flag:
            args.extend([self._config.prompt_flag, message])
        if self._session_id and self._config.resume_flag:
            args.extend([self._config.resume_flag, self._session_id])
        args.extend(self._attached_dir_args())

        cmd = [self._command] + args
        env = dict(os.environ)
        env.pop("CLAUDECODE", None)
        if self._env:
            env.update(self._env)

        self._running = True
        try:
            result = await asyncio.to_thread(
                subprocess.run, cmd,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd=self._workspace, env=env, timeout=300,
                creationflags=win_no_window_flags(),
            )
        except subprocess.TimeoutExpired:
            return "Error: sub-agent timed out after 5 minutes"
        finally:
            self._running = False

        stdout = result.stdout.decode("utf-8", errors="replace")
        stderr = result.stderr.decode("utf-8", errors="replace")

        if result.returncode != 0 and not stdout:
            return f"Error: sub-agent failed (exit {result.returncode}): {stderr}"

        if self._config.session_id_pattern:
            match = re.search(self._config.session_id_pattern, stdout)
            if match:
                self._session_id = match.group(1)

        return self._parse_output(stdout)

    def _parse_output(self, raw: str) -> str:
        lines = raw.strip().split("\n")
        response_parts = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("type") == "assistant":
                    message = obj.get("message", {})
                    for block in message.get("content", []):
                        if isinstance(block, dict) and block.get("type") == "text":
                            response_parts.append(block["text"])
                        elif isinstance(block, dict) and block.get("text"):
                            response_parts.append(block["text"])
                elif obj.get("type") == "tool_use":
                    tool_name = obj.get("name", "unknown")
                    response_parts.append(f"[Using tool: {tool_name}]")
                elif obj.get("type") == "result":
                    if obj.get("subtype") == "error":
                        response_parts.append(f"Error: {obj.get('error', 'unknown')}")
            except json.JSONDecodeError:
                if line and not line.startswith("\x1b"):
                    response_parts.append(line)
        return "\n".join(response_parts) if response_parts else "(no response)"

    async def read_stream(self):
        return
        yield  # make this a generator

    async def stop(self) -> None:
        self._session_id = None

    def is_alive(self) -> bool:
        return self._running

    @property
    def session_id(self) -> str | None:
        return self._session_id
