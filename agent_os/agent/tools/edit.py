# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""EditTool — surgical find+replace within a file in the workspace."""

import json
import os

from ._path_utils import resolve_safe_in_session, topic_refusal
from .base import Tool, ToolResult


class EditTool(Tool):
    """Surgical find and replace within a file in the workspace."""

    def __init__(self, workspace: str, *, session_id: str | None = None,
                 worker: str | None = None, memory_home: str | None = None):
        self._workspace = os.path.realpath(workspace)
        # Session worktree: see WriteTool (orbital/ paths go to memory_home).
        self._memory_home = os.path.realpath(memory_home) if memory_home else None
        # Spec 065: who this tool writes for, so the file-history version is
        # exact (the session's Orbital mark, or the native fanout worker's).
        self._session_id = session_id
        self._worker = worker
        self.name = "edit"
        self.description = "Find and replace text in a file within the workspace."
        self.parameters = {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path within your workspace. Use a relative path like 'src/main.py' or 'docs/notes.md'. Do NOT start with '/' and do NOT pass an absolute path."},
                "old_text": {"type": "string", "description": "Exact text to find"},
                "new_text": {"type": "string", "description": "Replacement text"},
            },
            "required": ["path", "old_text", "new_text"],
        }

    def execute(self, **arguments) -> ToolResult:
        try:
            path = arguments.get("path", "")
            old_text = arguments.get("old_text", "")
            new_text = arguments.get("new_text", "")

            resolved = resolve_safe_in_session(self._workspace, self._memory_home, path)
            if resolved is None:
                return ToolResult(content=f"Error: path outside workspace: {path}")
            if why := topic_refusal(resolved, self._memory_home or self._workspace):
                return ToolResult(content=f"Error: could not edit {path}: {why}")

            if not os.path.isfile(resolved):
                return ToolResult(content=f"Error: file not found: {path}")

            with open(resolved, "r", encoding="utf-8") as f:
                content = f.read()

            count = content.count(old_text)

            if count == 0:
                # Memory entry files: every bullet carries a hidden
                # `<!--mem …-->` line that the injected prompt view strips
                # (spec 089 v2, all three files since spec 124), so an
                # old_text spanning a bullet and its detail never matches the
                # raw bytes. Retry against the comment-stripped view; the write
                # chokepoint below re-attaches every unchanged bullet's id.
                from agent_os.agent import memory_entries, topics, user_flags
                home = self._memory_home or self._workspace
                if (memory_entries.memory_key_for_path(resolved, home) in memory_entries.ENTRY_KEYS
                        or (topics.active(home) and topics.page_name_for_path(resolved, home))):
                    stripped = user_flags.strip_mem_comments(content)
                    if stripped != content and stripped.count(old_text) == 1:
                        content = stripped
                        count = 1

            if count == 0:
                # Honest, actionable error. Name the file, explain the likely
                # cause, and instruct a re-read — the model usually fails here
                # because it built old_text from a stale/truncated view rather
                # than the current bytes. Echo the FULL old_text (not a 50-char
                # preview) so two genuinely different failed edits produce two
                # genuinely different error strings. Matching stays exact.
                return ToolResult(content=(
                    f"Error: old_text not found in {path}. The text you tried to "
                    f"replace is not present in the current file — it may have been "
                    f"edited since you last read it, or truncated from context. "
                    f"Re-read {path} now, then retry the edit using the exact "
                    f"current text.\n\nThe old_text that was not found:\n{old_text}"
                ))

            if count > 1:
                return ToolResult(content="Error: multiple matches found (expected exactly 1)")

            # Exactly one match — replace it
            new_content = content.replace(old_text, new_text, 1)

            # Layer-1 memory files: stamp metadata + enforce format on the
            # resulting content (shared persist path — caps cannot be bypassed
            # via edit). No-op for non-memory files.
            from agent_os.agent import memory_entries, topic_record, topics
            new_content = topic_record.label_new(self._memory_home or self._workspace, resolved, new_content)
            new_content, warns = memory_entries.process_on_write(self._memory_home or self._workspace, resolved, new_content)

            # Spec 065: the write and its version are one step under the
            # project's history lock (the watcher echo then records nothing).
            from agent_os.history import recording, tool_attrib
            with recording(resolved, tool_attrib(self._session_id, worker=self._worker)):
                with open(resolved, "w", encoding="utf-8") as f:
                    f.write(new_content)

            topics.after_write(self._memory_home or self._workspace, resolved)
            warns = [*warns, *topic_record.not_kept(self._memory_home or self._workspace, resolved, new_content)]

            out = json.dumps({"path": path, "status": "success", "replacements": 1})
            if warns:
                out += "\n\nNote: " + " ".join(warns)
            return ToolResult(content=out)
        except Exception as e:
            return ToolResult(content=f"Error: {str(e)}")
