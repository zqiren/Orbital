# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The project context page's data: one read-only answer per project.

The shape follows the Orbit plugin's project page
(``src/orbital_plugin/dashboard/project.py`` ``build`` / ``tally`` /
``count_entries``; same owner, GPL-3.0-or-later), fed from what the app
already has instead of the plugin's own scan:

* **sessions** — the project's session list as the session column shows it
  (Orbital's own sessions and the native sessions imported from other
  agents' history), automation runs left out (they are grouped under their
  automation in the column and are not conversations the user had);
* **tokens** — ``tokens.py``: Orbital's ledger, and the plugin's Claude Code
  / Codex readers for imported native transcripts. A session with no record
  has ``None``; an agent with none at all has no figure;
* **artifacts** — ``artifacts.py``: the file history's attributed writes and
  the imported sessions' own edits, by the plugin's artifact rule;
* **memory** — ``memory.py`` (the plugin's reader), each file with who wrote
  it (the entries' ``by`` marks and the file history of the file);
* **unfinished** — the app's own left-off rule (``left_off_for_project``).

Nothing is written. Every file read is cached by its modification time and
size (the ledger and the history are read only past where the last read
stopped), so a page load on a project with hundreds of sessions re-reads
only what changed. Blocking: call it off the event loop.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

from agent_os.context_page import artifacts as art
from agent_os.context_page import memory
from agent_os.context_page import tokens as tok

logger = logging.getLogger(__name__)

ORBITAL = "orbital"


def session_agent(entry: dict) -> str:
    """Whose session this is: the native agent of an imported one, else the
    worker it is pinned to, else Orbital's manager."""
    imported = entry.get("imported") if isinstance(entry.get("imported"), dict) else None
    if imported and isinstance(imported.get("agent"), str) and imported["agent"]:
        return imported["agent"]
    pinned = entry.get("pinned_target")
    if isinstance(pinned, str) and pinned:
        return pinned
    return ORBITAL


def is_listed(entry: dict) -> bool:
    """A conversation of the project's: not an automation run, not the
    memory session."""
    return not entry.get("trigger_type") and entry.get("origin") not in ("memory",)


def _tally(slug: str) -> dict:
    """One agent's empty counts; ``tokens`` None until a session of it has
    a recorded figure (no figure, never zero)."""
    return {"sessions": 0, "tokens": None, "artifacts": 0, "edits": 0, "entries": 0}


def build(*, workspace: str, entries: list[dict], ledger: dict[str, dict[str, int]],
          native: dict[str, int | None], native_paths: dict[str, str],
          native_written: dict[str, dict[str, tuple[int, bool]]],
          versions: list[dict], mem: dict, unfinished: dict[str, dict]) -> dict:
    """Pure assembly (no I/O but ``os.path.isfile`` for an artifact's
    ``exists``).

    ``entries``: the session list rows. ``ledger``: ``{session_id: {agent:
    tokens}}``. ``native``: ``{native path: tokens or None}``;
    ``native_paths``: ``{session_id: native path}`` of imported sessions.
    ``native_written``: ``{session_id: {rel: (edits, created)}}`` of imported
    sessions. ``versions``: ``artifacts.read_versions`` rows. ``unfinished``:
    ``{session_id: {"cause", "resets_at"}}``."""
    listed = [e for e in entries if is_listed(e) and isinstance(e.get("session_id"), str)]
    ids = {e["session_id"] for e in listed}
    # A session is known by its id and its uuid (the same since seam 3).
    alias = {}
    for e in listed:
        alias[e["session_id"]] = e["session_id"]
        if isinstance(e.get("session_uuid"), str):
            alias[e["session_uuid"]] = e["session_id"]

    # -- artifacts: one lineage row per (file, session)
    arts: dict[str, dict] = {}
    worked: dict[str, set[str]] = {sid: set() for sid in ids}

    def add(rel: str, sid: str, agents: list[str], at: str | None, edits: int, created: bool):
        a = arts.setdefault(rel, {"rel": rel, "name": rel.rsplit("/", 1)[-1], "lineage": {}})
        row = a["lineage"].setdefault(sid, {"session": sid, "agents": {}, "at": None,
                                            "edits": 0, "created": False})
        row["edits"] += edits
        row["created"] = row["created"] or created
        for g in agents:
            row["agents"][g] = row["agents"].get(g, 0) + edits
        if at and (row["at"] is None or at > row["at"]):
            row["at"] = at

    for v in versions:
        if not art.is_artifact(v["path"]):
            continue
        for s in v["sessions"]:
            sid = alias.get(s["session_id"])
            if sid is None:
                continue
            add(v["path"], sid, s["agents"], v["ts"], 1, v["kind"] == "create")
            worked[sid].update(s["agents"])
    by_session_entry = {e["session_id"]: e for e in listed}
    for sid, written in native_written.items():
        if sid not in ids:
            continue
        agent = session_agent(by_session_entry[sid])
        at = by_session_entry[sid].get("last_activity_at")
        for rel, (edits, created) in written.items():
            if art.is_artifact(rel):
                add(rel, sid, [agent], at, max(1, edits), created)

    # -- sessions
    sessions = []
    for e in listed:
        sid = e["session_id"]
        agent = session_agent(e)
        per = {}
        for key in {sid, e.get("session_uuid")}:
            if isinstance(key, str):
                for g, n in (ledger.get(key) or {}).items():
                    per[g] = per.get(g, 0) + n
        path = native_paths.get(sid)
        if path is not None:
            # An imported session: its transcript holds its own agent's
            # replies (also those after it was continued here, which resume
            # the same native thread), so that agent's ledger rows are not
            # added on top.
            per.pop(agent, None)
            n = native.get(path)
            if n is not None:
                per[agent] = per.get(agent, 0) + n
        total = sum(per.values()) if per else None
        agents_here = {agent} | set(per) | worked.get(sid, set())
        n_art = sum(1 for a in arts.values() if sid in a["lineage"])
        stop = unfinished.get(sid)
        sessions.append({
            "id": sid, "agent": agent, "agents": sorted(agents_here),
            "title": e.get("name") if isinstance(e.get("name"), str) else None,
            "at": e.get("last_activity_at"),
            "tokens": total, "token_agents": per,
            "artifacts": n_art,
            "imported": path is not None or bool((e.get("imported") or {}).get("agent")),
            "unfinished": stop is not None,
            "cause": stop.get("cause") if stop else None,
            "resets_at": stop.get("resets_at") if stop else None,
        })
    sessions.sort(key=lambda s: (s["at"] or ""), reverse=True)

    # -- artifacts out
    out_arts = []
    for a in arts.values():
        lineage = sorted(a["lineage"].values(), key=lambda r: r["at"] or "", reverse=True)
        by: dict[str, int] = {}
        for r in lineage:
            for g, n in r["agents"].items():
                by[g] = by.get(g, 0) + n
        dated = [r["at"] for r in lineage if r["at"]]
        rel = a["rel"]
        out_arts.append({
            "rel": rel, "name": a["name"],
            "dir": rel.rsplit("/", 1)[0] if "/" in rel else "",
            "exists": os.path.isfile(os.path.join(workspace, *rel.split("/"))),
            "agents": by, "edits": sum(by.values()), "sessions": len(lineage),
            "first_at": min(dated) if dated else None, "at": max(dated) if dated else None,
            "lineage": [{"session": r["session"], "agents": r["agents"], "at": r["at"],
                         "edits": r["edits"], "created": r["created"]} for r in lineage],
        })
    out_arts.sort(key=lambda x: (x["at"] or "", x["rel"]), reverse=True)

    # -- per agent
    by_agent: dict[str, dict] = {}
    for s in sessions:
        for g in s["agents"]:
            by_agent.setdefault(g, _tally(g))["sessions"] += 1
        for g, n in s["token_agents"].items():
            b = by_agent.setdefault(g, _tally(g))
            b["tokens"] = (b["tokens"] or 0) + n
    for a in out_arts:
        for g, n in a["agents"].items():
            b = by_agent.setdefault(g, _tally(g))
            b["artifacts"] += 1
            b["edits"] += n

    # -- memory: who wrote each file
    files = []
    for f in mem["files"]:
        hist = art.memory_writers(versions, f["path"])
        writers = list(hist["agents"])
        you = hist["you"]
        last = hist["last"][:10] if hist["last"] else None
        for e in f["entries"]:
            if e.get("by") and e["by"] not in writers:
                writers.append(e["by"])
            if e.get("edited"):
                you = True
            for d in (e.get("edited"), e.get("touched"), e.get("created")):
                day = d[:10] if isinstance(d, str) else None
                if day and len(day) == 10 and (last is None or day > last):
                    last = day
            if e.get("by"):
                b = by_agent.setdefault(e["by"], _tally(e["by"]))
                b["entries"] += 1
        files.append({**f, "writers": writers, "you": you, "last": last,
                      "count": None if f["key"] == memory.GOALS else len(f["entries"])})
    learnings = sum(len(f["entries"]) for f in mem["files"] if f["key"] in ("decisions", "lessons"))

    known = [s["tokens"] for s in sessions if s["tokens"] is not None]
    return {
        "sessions": sessions,
        "artifacts": out_arts,
        "by_agent": by_agent,
        "tokens": sum(known) if known else None,
        "memory": {"exists": mem["exists"], "loads": mem["loads"], "files": files},
        "learnings": learnings,
    }


# --------------------------------------------------------------------------
# The one entry point: gather from disk, then build
# --------------------------------------------------------------------------


def project_context(project: dict, entries: list[dict], *, scanner=None,
                    left_off: dict | None = None) -> dict:
    """The page for one project. ``entries``: the session list rows (the
    session column's). ``scanner``: the app's history scanner (for an
    imported session's own edits), or None. ``left_off``: an answer of
    ``left_off_for_project`` (its ``unfinished`` marks the sessions that
    stopped abnormally), or None."""
    from agent_os.agent.project_paths import ProjectPaths

    workspace = os.path.normpath(project.get("workspace") or "")
    header = {
        "id": project.get("project_id"),
        "name": project.get("name") or os.path.basename(workspace.rstrip(os.sep)) or workspace,
        "workspace": workspace,
        "exists": os.path.isdir(workspace),
        # The folder as the page prints it: the home folder as "~".
        "path": short_path(workspace),
    }
    if not header["exists"]:
        mem = {"exists": False, "loads": 0, "files": [memory.read_file(workspace, k) for k in memory.FILES]}
        data = build(workspace=workspace, entries=[], ledger={}, native={}, native_paths={},
                     native_written={}, versions=[], mem=mem, unfinished={})
        return {"project": header, **data, "now": _now()}

    ledger = tok.read_ledger(ProjectPaths(workspace).ledger_file)
    versions = art.read_versions(workspace)
    mem = memory.read_memory(workspace)

    # Imported sessions: their native transcript (tokens) and own edits.
    listed = [e for e in entries if is_listed(e)]
    imported = {e["session_id"]: e["imported"] for e in listed
                if isinstance(e.get("imported"), dict) and e["imported"].get("native_id")}
    native_paths: dict[str, str] = {}
    native_written: dict[str, dict[str, tuple[int, bool]]] = {}
    if imported and not project.get("is_scratch"):
        try:
            from agent_os.onboarding.session_import import list_native_sessions
            natives = {(n.agent, n.native_id): n for n in list_native_sessions(
                workspace, members=project.get("imported_sessions") or None)}
        except Exception:
            logger.warning("context page: native listing failed", exc_info=True)
            natives = {}
        for sid, imp in imported.items():
            n = natives.get((imp.get("agent"), imp.get("native_id")))
            if n is not None:
                native_paths[sid] = n.path
        if scanner is not None:
            native_written = _native_written(project, workspace, scanner, imported)
    native = tok.native_tokens(
        [(imported[sid].get("agent"), path) for sid, path in native_paths.items()])

    unfinished = {}
    for u in (left_off or {}).get("unfinished") or []:
        if isinstance(u, dict) and isinstance(u.get("session_id"), str):
            unfinished[u["session_id"]] = {"cause": u.get("cause"), "resets_at": u.get("resets_at")}

    data = build(workspace=workspace, entries=entries, ledger=ledger, native=native,
                 native_paths=native_paths, native_written=native_written,
                 versions=versions, mem=mem, unfinished=unfinished)
    return {"project": header, **data, "now": _now()}


def _native_written(project: dict, workspace: str, scanner, imported: dict) -> dict:
    """``{session_id: {rel: (edits, created)}}``: the files each imported
    session's own write tools touched inside the project folder (the app's
    history reader)."""
    from agent_os.onboarding.session_import import imported_session_id
    try:
        # Every scanned session, matched by id to the imported ones the list
        # shows (not the left-off noise filter: a session the column lists
        # is on the page, and so are the files it wrote).
        sessions = scanner.collect()
    except Exception:
        logger.warning("context page: history unavailable", exc_info=True)
        return {}
    want = set(imported)
    out: dict[str, dict[str, tuple[int, bool]]] = {}
    root = workspace.rstrip(os.sep) + os.sep
    for s in sessions:
        sid = imported_session_id(s.agent, s.native_id)
        if sid not in want:
            continue
        files: dict[str, tuple[int, bool]] = {}
        for path, n in list((s.edits or {}).items()) + list((s.creates or {}).items()):
            if not isinstance(path, str) or not os.path.isabs(path):
                continue
            norm = os.path.normpath(path)
            if not norm.startswith(root):
                continue
            rel = os.path.relpath(norm, workspace).replace(os.sep, "/")
            edits, created = files.get(rel, (0, False))
            files[rel] = (edits + int(n or 0), created or path in (s.creates or {}))
        if files:
            out[sid] = files
    return out


def short_path(path: str, home: str | None = None) -> str:
    home = os.path.normpath(home or os.path.expanduser("~"))
    if home and home != os.sep and (path == home or path.startswith(home.rstrip(os.sep) + os.sep)):
        return "~" + path[len(home):]
    return path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
