# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The working rules a sub-agent is sent, and its start memory.

Builds the inheritance template that lets sub-agents read project state
(PROJECT_STATE.md, DECISIONS.md, etc.) and their own MEMORY.md without
relying on management-agent context. It travels in the worker's message, as
part of Orbital's block (spec 229), never in a system prompt.

The renderer is path-aware (paths are substituted from the workspace) but
does NOT inline the contents of those files. Sub-agents read on demand.
The rendered string is freshly produced per dispatch — callers MUST NOT
cache it across dispatches; freshness on layer-1 file paths matters.
"""

import os

from agent_os.agent import agent_notes, memory_entries, topic_record, topic_views, topics
from agent_os.agent.project_paths import ProjectPaths
from agent_os.utils.text_io import read_text_lenient

# The memory files a pinned worker's first message carries, and the most each
# may weigh (tokens): about 6,000 in a mature project, besides the notes other
# agents keep (agent_notes.SECTION_TOKENS). Its own numbers and its own
# selection, not the built-in agent's (memory_entries.newest_view: pinned
# entries, then the newest, one line each); the rest is read on disk.
# INDEX.md is not in it: it stays a path in the working rules.
START_MEMORY_BUDGETS: dict[str, int] = {
    "state": 2000, "decisions": 2000, "lessons": 2000}

# The order they are sent in, after the notes other agents keep: least often
# changed first, so two sessions started close together share the longest
# possible beginning.
START_MEMORY_ORDER = ("lessons", "decisions", "state")

START_MEMORY_HEADER = (
    "Project memory (from Orbital): this project's recorded state, decisions "
    "and lessons as of the start of this session. The files on disk, named "
    "above each part, are the current version.")
START_MEMORY_FOOTER = topic_views.FOOTER
#: The same wrapper when the working rules come without the memory files.
WORKING_HEADER = "Project memory (from Orbital): how to work in this project."


# MEMORY.md header for newly created sub-agent memory files. Used by the
# daemon when it lazily creates a sub-agent's MEMORY.md on first dispatch.
MEMORY_MD_HEADER = (
    "# MEMORY for {agent_slug}\n"
    "\n"
    "This is your long-term memory across dispatches in this project.\n"
    "Append entries below.\n"
    "\n"
    "---\n"
    "\n"
)


def _memory_md_path(workspace: str, agent_slug: str) -> str:
    """Path to a sub-agent's MEMORY.md file."""
    return os.path.join(
        ProjectPaths(workspace).sub_agent_dir(agent_slug),
        "MEMORY.md",
    )


def _has_content(path: str) -> bool:
    """True when ``path`` is a readable file with non-whitespace text.

    The user-level files are named to a worker only then, so it is never sent
    to a read that fails or returns nothing. Never raises.
    """
    if not path:
        return False
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return bool(f.read().strip())
    except OSError:
        return False


def user_files_lines(global_preferences_path: str, user_memory_path: str) -> list[str]:
    """The block naming the user's own files, as lines; ``[]`` when neither
    has content. Never raises."""
    # 2026-12-21: a rule the user sets in Global Settings reached only the
    # management agent. Workers get the paths, like the project files;
    # standing rules, so "read them", not "the ones the task needs".
    user_files = [(p, label) for p, label in (
        (global_preferences_path, "global preferences"),
        (user_memory_path, "what the user has said about themselves"),
    ) if _has_content(p)]
    if not user_files:
        return []
    return ["The user's own preferences, the same in every project. "
            "Read them; they apply to you:"] + [
        f"- {path}   — {label}" for path, label in user_files]


def start_memory_block(workspace: str, handle: str = "", *,
                       lead: list[str] | tuple = (), memory: bool = True) -> str:
    """The block of a project without topic files, or "" with nothing to say:
    ``lead`` (``topic_views.working_lead``), then with ``memory`` the
    project's memory for a pinned worker's first message: the notes that
    agents other than ``handle`` keep, with what each holds
    (``agent_notes.section``), then each memory file's newest entries
    (``memory_entries.newest_view``). A pure function of its input and the
    files (no clock, no ids), because the text stays in the worker's prompt
    cache for the life of its thread. Writes nothing but the notes' lines it
    had to make."""
    parts = _start_memory_parts(workspace, handle) if memory and workspace else []
    if not parts and not lead:
        return ""
    return "\n\n".join([START_MEMORY_HEADER if parts else WORKING_HEADER,
                        *lead, *parts, START_MEMORY_FOOTER])


def _start_memory_parts(workspace: str, handle: str) -> list[str]:
    paths = ProjectPaths(workspace)
    files = {"state": paths.project_state, "decisions": paths.decisions,
             "lessons": paths.lessons}
    notes = agent_notes.section(workspace, handle)
    parts = [notes] if notes else []
    for key in START_MEMORY_ORDER:
        view = memory_entries.newest_view(
            read_text_lenient(files[key]), key, START_MEMORY_BUDGETS[key], files[key])
        # A new project's file holds its format line and headings at most:
        # nothing recorded yet.
        if view:
            parts.append(f"[{files[key]}]\n{view}")
    return parts


def _pinned_dropped_asks(workspace: str) -> list[str]:
    """Texts of the user's recently dropped asks, for the pinned contract.

    Closes the append-resurrection window (spec 074 §3.5): a pinned worker
    writes Layer-1 directly and never sees the management agent's runtime
    block, so the prompt itself carries the "never re-propose" list. Since
    spec 089 that list is the user's dropped asks in ASKS.md (same selection
    as the runtime block) instead of retractions.md. Best-effort: an
    unreadable file yields an empty list, never a render failure.
    """
    try:
        from agent_os.agent.asks import dropped_texts
        return dropped_texts(ProjectPaths(workspace).orbital_dir)
    except Exception:
        return []


def render_sub_agent_prompt(
    workspace: str,
    namespace: str | None,
    agent_slug: str,
    enabled_sub_agents: list[str],
    *,
    pinned: bool = False,
    background_jobs: str | None = None,
    working_dir: str | None = None,
    base_branch: str | None = None,
    background_record: bool = False,
    record_request: bool = True,
    global_preferences_path: str = "",
    user_memory_path: str = "",
) -> str:
    """Render the working rules this sub-agent is sent.

    Args:
        workspace: Absolute path to the project workspace.
        namespace: Reserved for future per-namespace overrides; unused in v1.
        agent_slug: The sub-agent's slug (e.g. 'claude-code').
        enabled_sub_agents: Slugs of all enabled sub-agents in this project,
            including the current one. Peers whose MEMORY.md does not yet
            exist on disk are omitted from the rendered prompt to avoid
            steering the agent to issue Read calls that fail.
        pinned: Spec 074 — this spawn serves a chat session pinned directly
            to this worker (no management agent mediates). The Layer-1 ban is
            REPLACED by the narrow append/targeted-edit write contract plus
            the user's recently dropped asks.
        background_jobs: Spec 134 Part B — the launcher paragraph for a
            worker whose shell is its own (Pi), appended as its own block.
        working_dir: The session's git worktree when it works in one (the
            worker's cwd); None = the project folder. Adds one line.
        base_branch: The branch that worktree was started from (None for a
            checkout the user made or a detached start). The current branch
            is never named: the worker may rename or switch it.
        background_record: Spec 224 — this agent's end-of-turn record runs on
            a fork of its session (Claude Code, Codex), so the pinned text
            says Orbital records in the background. Fixed per agent, never
            per session: a session that falls back to the in-session record
            keeps the same prompt (that message explains itself). With topics
            it also picks the form of the "Recording" section: the reply for
            these agents, the file tools for the others.
        record_request: Whether Orbital records after this worker's turns at
            all. False (no record turn for its transport, or a session with
            no project): the pinned text promises none, and the memory files
            are written only when the user asks. Wins over
            ``background_record``.
        global_preferences_path / user_memory_path: The user's own files, the
            same ones the management agent inlines (AgentConfig carries both;
            ``user_memory_path`` is "" when the user-memory toggle is off).
            Each is named only when it has content at render time.

    Returns:
        The rendered text. Callers must not cache it.
    """
    paths = ProjectPaths(workspace)
    orbital = paths.orbital_dir
    own_memory = _memory_md_path(workspace, agent_slug)

    # Collect peers (other sub-agents) that have an existing MEMORY.md.
    # Per dispatcher disambiguation #1: enumerate ONLY peers whose
    # MEMORY.md actually exists at dispatch time.
    peers_with_memory: list[str] = []
    for peer_slug in enabled_sub_agents or []:
        if peer_slug == agent_slug:
            continue
        peer_path = _memory_md_path(workspace, peer_slug)
        if os.path.isfile(peer_path):
            peers_with_memory.append(peer_path)

    # 1203 batch 2: no names-only "Available skills:" line. Every CLI
    # worker message (pinned, manager dispatch, queue, automation) goes out
    # through SubAgentManager._dispatch_prompt_locked, which prepends the
    # described catalog (skills.worker_skills_note) to the worker's first
    # message and again when it changes. The skills folder stays named below.
    lines: list[str] = []
    lines.append(f"You are a sub-agent dispatched within an Orbital project at {workspace}.")
    if working_dir and os.path.normpath(working_dir) != os.path.normpath(workspace):
        started = f", started from `{base_branch}`" if base_branch else ""
        lines.append(f"This session works in a git worktree of it{started}: {working_dir} "
                     "(your current folder). Make code changes there; the project files "
                     "below stay at the paths given.")
    lines.append("")
    # 1109 W1: a dispatched worker already gets a self-contained brief and
    # the chat recap; a mandatory read of all six paths cost 4-6 reads per
    # dispatch before any work.
    lines.append("Project context lives in these files; read the ones the task needs:")
    lines.append(f"- {paths.project_state}   — current task state")
    topic_pages = topics.active(workspace)
    if topic_pages:
        # The first message of the conversation brings the index and the
        # user's rules as text (topic_views), so this only names the places.
        lines.append(f"- {paths.index}         — index: key files, then one line per topic saying when to open its list")
        lines.append(f"- {topics.topics_dir(workspace)}{os.sep}       — one folder per topic: _list.md has one line per note, "
                     "each note (a decision, lesson or fact) is one file; open a topic's list BEFORE you do "
                     "what its index line describes, then the notes that bear on it")
    else:
        lines.append(f"- {paths.decisions}       — project decisions to respect")
        lines.append(f"- {paths.lessons}       — past learnings")
        lines.append(f"- {paths.index}         — navigation map (file tree + one line per file)")
    lines.append(f"- {paths.instructions_dir}{os.sep}      — user directives and project goals")
    lines.append(f"- {paths.skills_dir}{os.sep}            — reusable skills available in this project")
    lines.append("")
    # 2026-12-03 owner decision: the files guide the work, and a clear new
    # request wins. A dispatched worker may not write the memory files, so it
    # reports the change for the manager's record turn; a pinned worker
    # records it itself when the "[Orbital memory]" message comes.
    if pinned and not record_request:
        record = "record the change only if the user asks you to"
    elif pinned and background_record:
        record = "the change is recorded after your turn"
    elif pinned:
        record = "record the change when your turn ends"
    else:
        record = "say in your final reply what changed, so it gets recorded"
    lines.append(
        "They guide your work. When the user's request clearly changes something they "
        f"say, do what is asked and {record}. Ask for clarification only when it is "
        "unclear whether the request is meant to change it, or when the conflict is "
        "consequential and unresolved."
    )
    lines.append("")
    user_files = [] if topic_pages else user_files_lines(global_preferences_path, user_memory_path)
    if user_files:
        lines.extend(user_files)
        lines.append("")
    if topic_pages:
        # One memory for every agent. What its own notebook still holds is
        # named in the index until it is merged (topic_import).
        peers_with_memory = []
        if pinned and not record_request:
            how = "save what you learn there only when the user asks you to record it."
        elif pinned and background_record:
            how = "Orbital saves what you learn there after each turn."
        elif pinned:
            how = "save what you learn there when your turn ends and Orbital asks what to record."
        else:
            how = "say in your final reply what a later agent needs to know, so it gets saved there."
        lines.append(
            "The project state, the index and the topics are the one memory of this project, "
            "shared by every agent that works in it. Keep no notes about the project in a memory "
            f"of your own, where no other agent would see them: {how}"
        )
    else:
        lines.append("You have your own long-term memory at:")
        lines.append(f"  {own_memory}")
        lines.append("")
        lines.append(
            "Append to this file when you discover something worth remembering across "
            "dispatches — working approaches, things to avoid, recurring patterns."
        )
        lines.append(
            "This is your CLAUDE.md-equivalent for this project. Keep entries concise "
            "(target: under 2KB total). It is NOT for storing work artifacts; it is for "
            "your own curated memory."
        )

    # "Other sub-agents" section is rendered ONLY when at least one peer
    # has an existing MEMORY.md. Per dispatcher disambiguation #1:
    # "When ZERO peers have memory files, omit the entire 'Other sub-agents'
    # section, not render an empty list."
    if peers_with_memory:
        lines.append("")
        lines.append(
            "Other sub-agents in this project also have memory files. Read them when "
            "relevant context may live there:"
        )
        for peer_path in peers_with_memory:
            lines.append(f"- {peer_path}")

    if pinned:
        # Spec 074 §3.5/§3.6 — pinned-mode enrichment. Replaces the standard
        # Layer-1 ban below for pinned spawns ONLY: the user is talking to
        # this worker directly, so it is the session's only Layer-1 writer
        # and gets a narrow append/targeted-edit contract ("workers add, the
        # system tidies"). A background consolidation pass stamps/dedupes.
        lines.append("")
        lines.append(
            "PINNED MODE: you are conversing directly with the user; no "
            "manager is mediating this conversation."
        )
        lines.append(
            f"The user's standing goals and directives live under "
            f"{paths.instructions_dir}{os.sep}"
            + (" and are in the first message; they apply to you directly."
               if topic_pages else " — read them; they apply to you directly.")
        )
        lines.append("")
        # 1109: one write moment, the same as the manager's (spec 112):
        # when the run ends the daemon sends the "[Orbital memory]" message
        # (agent_manager._maybe_send_worker_memory_record) carrying the entry
        # rules (loop.MEMORY_SHAPE_RULES). Writing mid-run as well made two
        # write paths for the same facts, and a mid-run write suppressed the
        # record turn.
        lines.append("Project memory (pinned mode):")
        files = (f"{paths.project_state} and the topics" if topic_pages else
                 f"{paths.project_state}, {paths.decisions} and {paths.lessons}")
        if not record_request:
            lines.append(
                f"- {files} "
                "are not kept current from this conversation: write them only "
                "when the user asks you to record something; read them to "
                "answer whether something was recorded."
            )
        elif background_record:
            # Spec 224: the record runs on a fork of this session; the
            # session itself never sees the "[Orbital memory]" message.
            lines.append(
                f"- {files} "
                "are kept current, but not while you work: after each turn "
                "Orbital records them in the background from this "
                "conversation. Outside an \"[Orbital memory]\" message, write "
                "them only when the user asks you to record something; read "
                "them to answer whether something was recorded."
            )
        else:
            lines.append(
                f"- {files} "
                "are yours to keep current, but not while you work: when your "
                "turn ends, Orbital sends an \"[Orbital memory]\" message asking "
                "what to record"
                + (". Write them then, by the \"Recording\" rules below, or "
                   if topic_pages else
                   ", with the rules for an entry. Write them then, or ")
                + "when the user asks you to record something."
            )
        # Spec 221: the record turn keeps INDEX for pinned workers too, so
        # they may add or fix a line when the message asks — nothing more.
        asker = "an \"[Orbital memory]\" message" if record_request else "the user"
        outside = f"outside {asker} " if record_request else ""
        if topic_pages:
            lines.append(
                "- Never move notes between topics, or edit a _list.md or the part of "
                f"{paths.index} between its topics markers: Orbital does that. Make a new topic "
                "only when none fits: a folder with a _topic.md of one line saying when to look "
                f"there. Edit one of these files {outside}only when the user asks."
            )
        else:
            lines.append(
                "- NEVER reorganize, dedupe, trim, or rewrite these files or "
                f"{paths.index} wholesale. When {asker} "
                f"asks, you may add a line to {paths.index} or fix a line it "
                "names. Cleanup and other project chores stay with the system."
            )
        asks_file = os.path.join(orbital, "ASKS.md")
        lines.append(
            f"- Things waiting on the user that must outlive this "
            f"conversation (a date, something they will do themselves, a "
            f"decision they put off for later, or a to-do the user asks you "
            f"to record for them (not your own task list) — a TBD note in a "
            f"file is not an ask) go in {asks_file} — append-only: add "
            f"`- open <text>`; when the user answers one, add "
            f"`- done <id> \"<the user's own words>\"`. Never edit or delete "
            f"its lines."
        )
        dropped = _pinned_dropped_asks(workspace)
        if dropped:
            lines.append(
                "- The user dropped these — NEVER re-propose or add entries "
                "about: " + "; ".join(dropped) + ". They may only return by "
                "explicit user request."
            )
        lines.append(
            "Do not modify the other orbital-managed files (instructions/, except "
            f"instructions/project_goals.md when {asker} asks "
            "you to draft or revise it; sub_agents/"
            + (")." if topic_pages else " other than your own MEMORY.md).")
        )
        lines.append("")
    else:
        lines.append("")
        lines.append(
            "Do NOT modify these orbital-managed files: PROJECT_STATE.md, "
            + ("topics/, " if topic_pages else "")
            + "DECISIONS.md, LESSONS.md, INDEX.md, ASKS.md, instructions/, "
            "sub_agents/" + ("" if topic_pages else " (other than your own MEMORY.md)")
            + ". You can read them; "
            "do not write to them."
        )
        lines.append("")
    lines.append(
        "For your work artifacts (reports, generated files, screenshots, etc.), "
        "place them in appropriate paths within the workspace based on the "
        "artifact's nature. Use your judgment."
    )
    if background_jobs:
        lines.append("")
        lines.append(background_jobs)
    if topic_pages and pinned and record_request:
        lines.append("")
        lines.append(topic_record.recording(workspace, reply=background_record))

    # Suppress lint about unused arg without changing the public signature;
    # `namespace` is reserved for future per-namespace overrides.
    _ = namespace

    return "\n".join(lines)


def ensure_memory_md(workspace: str, agent_slug: str) -> str:
    """Lazily create the sub-agent's MEMORY.md if it does not exist.

    Returns the absolute path. Idempotent: existing files are left alone.
    """
    path = _memory_md_path(workspace, agent_slug)
    if os.path.isfile(path):
        return path
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(MEMORY_MD_HEADER.format(agent_slug=agent_slug))
    return path


# ---------------------------------------------------------------------------
# Workspace CLAUDE.md interference detection
# ---------------------------------------------------------------------------

# Case-insensitive substring tokens that, when present in workspace
# CLAUDE.md, indicate the user has likely written instructions that may
# fight Orbital's project-state inheritance directives. See spec §4.
_CONFLICT_TOKENS = (
    "skip reading",
    "don't read",
    "do not read",
    "ignore project",
    "ignore orbital",
)


def detect_claudemd_conflict(workspace: str) -> dict | None:
    """Inspect {workspace}/CLAUDE.md for conflicting tokens.

    Returns:
        None if the file does not exist or contains no conflicting tokens.
        Otherwise: {
            "claudemd_path": <abs path>,
            "content_hash": <sha256 hex digest of full file>,
            "matched_token": <first matched token (lowercased)>,
        }
    """
    import hashlib

    path = os.path.join(workspace, "CLAUDE.md")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
    except OSError:
        return None

    lower = content.lower()
    matched: str | None = None
    for token in _CONFLICT_TOKENS:
        if token in lower:
            matched = token
            break
    if matched is None:
        return None

    h = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()
    return {
        "claudemd_path": path,
        "content_hash": h,
        "matched_token": matched,
    }


def hash_claudemd(workspace: str) -> str | None:
    """Return the sha256 hex digest of {workspace}/CLAUDE.md, or None."""
    import hashlib

    path = os.path.join(workspace, "CLAUDE.md")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    return hashlib.sha256(data).hexdigest()
