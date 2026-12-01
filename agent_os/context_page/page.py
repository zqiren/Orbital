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
  / Codex readers for imported native transcripts. ``tokens`` is the
  project's spend: every ledger row, automation runs and sessions no longer
  listed included (see ``build``), so never less than the ledger's own sum.
  A session with no record has ``None``; an agent with none at all has no
  figure. ``tokens_by_day``: the same figures by local day, from the first
  day with tokens to today (every day listed, zero where none), summing to
  ``tokens``. ``tokens_fresh``: the same rows without the cached re-reads of
  context (fresh input, cache writes, output; ``tokens.py``), the page's
  headline; ``None`` exactly when ``tokens`` is. Each day of
  ``tokens_by_day`` carries its ``fresh`` share, summing to ``tokens_fresh``;
* **artifacts** — ``artifacts.py``: the file history's attributed writes (of
  any session of the project's: automation runs and deleted sessions too, see
  ``build``) and the imported sessions' own edits, by the plugin's artifact
  rule;
* **memory** — ``memory.py`` (the plugin's reader), each file with who wrote
  it (the entries' ``by`` marks and the file history of the file);
* **unfinished** — the app's own left-off rule (``left_off_for_project``),
  when the caller passes one. The route does not (the page draws no
  unfinished rows, and the rule costs seconds on a large project's first
  read): the fields stay, ``false`` / ``null``.

Nothing is written. Every file read is cached by its modification time and
size (the ledger and the history are read only past where the last read
stopped), so a page load on a project with hundreds of sessions re-reads
only what changed. Blocking: call it off the event loop.
"""

from __future__ import annotations

import logging
import os
from datetime import date, datetime, timedelta, timezone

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
          versions: list[dict], mem: dict, unfinished: dict[str, dict],
          ledger_days: dict | None = None, native_days: dict | None = None,
          threads: dict[str, list[str]] | None = None,
          today: str | None = None, found: dict[str, str] | None = None,
          ledger_fresh: dict | None = None, ledger_fresh_days: dict | None = None,
          native_fresh: dict | None = None, native_fresh_days: dict | None = None) -> dict:
    """Pure assembly (no I/O but ``os.path.isfile`` for an artifact's
    ``exists``).

    ``entries``: the session list rows (automation runs included).
    ``ledger``: ``{ledger session id: {agent: tokens}}`` — every row of the
    project's ledger. ``native``: ``{native path: tokens or None}``;
    ``native_paths``: ``{session_id: native path}`` of imported sessions.
    ``native_written``: ``{session_id: {rel: (edits, created)}}`` of imported
    sessions. ``versions``: ``artifacts.read_versions`` rows. ``unfinished``:
    ``{session_id: {"cause", "resets_at"}}``. ``ledger_days``: ``{ledger
    session id: {agent: {day: tokens}}}`` (``tokens.read_ledger_days``);
    ``native_days``: ``{native path: {day: tokens}}``; ``threads``: ``{native
    id: [Orbital session stem, …]}`` (``session_import.orbital_thread_owners``);
    ``today``: the local date (default: now). ``found``: ``{rel: mtime
    ISO}`` of the files in the folder the artifact rule takes
    (``artifacts.found_files``). ``ledger_fresh`` / ``ledger_fresh_days`` /
    ``native_fresh`` / ``native_fresh_days``: the same four, fresh tokens (no
    cached re-reads; ``tokens.read_ledger_fresh``, ``read_ledger_fresh_days``,
    ``native_usage_all``); a row with no fresh figure given counts 0.

    **The folder's own files**: a found file no session is recorded writing
    is an artifact too, listed after the agents' (``agents`` empty,
    ``edits`` and ``sessions`` 0, no lineage, ``first_at`` and ``at`` its
    modification time). It counts in no agent's or session's figures.

    **The total is the project's spend**: every ledger row counts, whoever
    its session was. A row goes to a listed session when its id is that
    session's, when it is a worker's native thread id that session's
    ``sub_agent_thread`` record names (``threads``), or when it is an
    imported session's own native id; any other row (an automation run, the
    memory session, a deleted session, a thread no record names) counts in
    the total, its agent's tokens and the day series, and in no session.

    An imported session's own agent is counted from its transcript, which
    holds also the replies Orbital's worker added when it was continued here:
    that agent's ledger rows for it are not added on top. Should the ledger
    have recorded more for it than the transcript holds (no transcript
    figure, a transcript cut short), the ledger's figure stands instead:
    one or the other, never both, never less than the ledger.

    ``by_agent[agent].sessions``: the column's sessions (conversations and
    automation runs) each counted once, under its own agent, so the figures
    add up to the session column's count.

    Each figure goes on the local days its own rows carry; what has no day (a
    row with no time, or no day data given) goes on its session's
    last-activity day (a row of no session: that id's last dated day, else
    today), so the series always sums to the total. A day after today (a
    clock set back) counts as today.

    **The fresh figures are the same rows.** Every choice above (which
    session a row belongs to; for an imported session, its transcript's or
    the ledger's figure) is made once on the totals and applied as made to
    the fresh figures, which go on the same days by the same fallbacks: the
    fresh series sums to ``tokens_fresh`` and no day's fresh share is above
    its total."""
    ledger_days = ledger_days or {}
    native_days = native_days or {}
    ledger_fresh = ledger_fresh or {}
    ledger_fresh_days = ledger_fresh_days or {}
    native_fresh = native_fresh or {}
    native_fresh_days = native_fresh_days or {}
    threads = threads or {}
    today = today or tok.today()
    series: dict[str, int] = {}
    series_fresh: dict[str, int] = {}
    listed = [e for e in entries if is_listed(e) and isinstance(e.get("session_id"), str)]
    ids = {e["session_id"] for e in listed}
    # A session is known by its id and its uuid (the same since seam 3).
    alias = {}
    for e in listed:
        alias[e["session_id"]] = e["session_id"]
        if isinstance(e.get("session_uuid"), str):
            alias[e["session_uuid"]] = e["session_id"]
    others = [e for e in entries if not is_listed(e) and isinstance(e.get("session_id"), str)]
    other_alias = {}
    for e in others:
        for key in (e["session_id"], e.get("session_uuid")):
            if isinstance(key, str) and key not in alias:
                other_alias[key] = e["session_id"]
    entry_of = {e["session_id"]: e for e in listed + others}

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

    # A write of any session of the project's is an artifact of it: a listed
    # session's, an automation run's (not a conversation, still the
    # project's work), a deleted session's. The lineage row keeps the id it
    # was written under; only a listed one is in ``sessions``.
    for v in versions:
        if not art.is_artifact(v["path"]):
            continue
        for s in v["sessions"]:
            key = s["session_id"]
            sid = alias.get(key)
            if sid is not None:
                worked[sid].update(s["agents"])
            else:
                sid = other_alias.get(key, key)
            add(v["path"], sid, s["agents"], v["ts"], 1, v["kind"] == "create")
    by_session_entry = {e["session_id"]: e for e in listed}
    for sid, written in native_written.items():
        if sid not in ids:
            continue
        agent = session_agent(by_session_entry[sid])
        at = by_session_entry[sid].get("last_activity_at")
        for rel, (edits, created) in written.items():
            if art.is_artifact(rel):
                add(rel, sid, [agent], at, max(1, edits), created)

    # -- tokens: every ledger row to the listed session it belongs to, or to
    # the project alone
    imported_native: dict[tuple[str, str], str] = {}
    for e in listed:
        imp = e.get("imported") if isinstance(e.get("imported"), dict) else None
        if imp and isinstance(imp.get("native_id"), str) and imp["native_id"]:
            imported_native[(session_agent(e), imp["native_id"])] = e["session_id"]

    def owner(key: str, agent: str) -> tuple[str | None, bool]:
        """(session id, listed?) of one ledger key's rows of one agent."""
        if key in alias:
            return alias[key], True
        if (agent, key) in imported_native:
            return imported_native[(agent, key)], True
        if key in other_alias:
            return other_alias[key], False
        stems = threads.get(key) or []
        for s in stems:
            if s in alias:
                return alias[s], True
        for s in stems:
            if s in other_alias:
                return other_alias[s], False
        return (stems[0] if stems else None), False

    # listed id -> agent -> [tokens, {day: tokens}, fresh, {day: fresh}]
    own: dict[str, dict[str, list]] = {}
    rest: dict[str, int] = {}                # agent -> tokens of no listed session
    rest_fresh: dict[str, int] = {}          # the same rows, fresh
    for key, per_agent in ledger.items():
        key_days = ledger_days.get(key) or {}
        key_fresh = ledger_fresh.get(key) or {}
        key_fresh_days = ledger_fresh_days.get(key) or {}
        for g, n in per_agent.items():
            sid, is_own = owner(key, g)
            dm = key_days.get(g) or {}
            nf = key_fresh.get(g) or 0
            dmf = key_fresh_days.get(g) or {}
            if is_own:
                slot = own.setdefault(sid, {}).setdefault(g, [0, {}, 0, {}])
                slot[0] += n
                for d, k in dm.items():
                    slot[1][d] = slot[1].get(d, 0) + k
                slot[2] += nf
                for d, k in dmf.items():
                    slot[3][d] = slot[3].get(d, 0) + k
                continue
            rest[g] = rest.get(g, 0) + n
            rest_fresh[g] = rest_fresh.get(g, 0) + nf
            # A row of no listed session: on its own day; with no day, on
            # its session's last activity, else that id's last dated day.
            fallback = tok.local_day((entry_of.get(sid) or {}).get("last_activity_at")) if sid else None
            if fallback is None:
                dated_days = [d for m in key_days.values() for d in m if d]
                fallback = max(dated_days) if dated_days else today
            _put_days(series, [dm], n, fallback, today)
            _put_days(series_fresh, [dmf], nf, fallback, today)

    # -- sessions
    sessions = []
    fresh_of: dict[str, int] = {}            # listed id -> fresh tokens (not in the answer)
    for e in listed:
        sid = e["session_id"]
        agent = session_agent(e)
        rows = own.get(sid) or {}
        per = {g: v[0] for g, v in rows.items()}
        day_src = {g: v[1] for g, v in rows.items()}
        per_fresh = {g: v[2] for g, v in rows.items()}
        day_src_fresh = {g: v[3] for g, v in rows.items()}
        path = native_paths.get(sid)
        if path is not None:
            # An imported session: its transcript holds its own agent's
            # replies (also those after it was continued here, which resume
            # the same native thread), so that agent's ledger rows are not
            # added on top; the ledger's figure stands only where the
            # transcript holds less (see the docstring).
            n = native.get(path)
            if n is not None and n >= per.get(agent, 0):
                per[agent] = n
                day_src[agent] = native_days.get(path) or {}
                # the same choice for the fresh figure: the transcript's
                per_fresh[agent] = native_fresh.get(path) or 0
                day_src_fresh[agent] = native_fresh_days.get(path) or {}
        total = sum(per.values()) if per else None
        if total is not None:
            fresh_of[sid] = sum(per_fresh.get(g, 0) for g in per)
        if total:
            fallback = min(tok.local_day(e.get("last_activity_at")) or today, today)
            _put_days(series, list(day_src.values()), total, fallback, today)
            _put_days(series_fresh, [day_src_fresh.get(g) or {} for g in day_src], fresh_of[sid], fallback, today)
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
    # the folder's own files, after the agents' work
    ground = []
    for rel, at in (found or {}).items():
        if rel in arts or not art.is_artifact(rel):
            continue
        ground.append({"rel": rel, "name": rel.rsplit("/", 1)[-1], "dir": rel.rsplit("/", 1)[0] if "/" in rel else "",
                       "exists": True, "agents": {}, "edits": 0, "sessions": 0,
                       "first_at": at, "at": at, "lineage": []})
    ground.sort(key=lambda x: (x["at"] or "", x["rel"]), reverse=True)

    # -- per agent: the column's sessions (automation runs too) once each,
    # under its own agent; every token of the ledger
    by_agent: dict[str, dict] = {}
    for e in listed + [e for e in others if e.get("trigger_type")]:
        by_agent.setdefault(session_agent(e), _tally(session_agent(e)))["sessions"] += 1
    for s in sessions:
        for g, n in s["token_agents"].items():
            b = by_agent.setdefault(g, _tally(g))
            b["tokens"] = (b["tokens"] or 0) + n
    for g, n in rest.items():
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

    known = [s["tokens"] for s in sessions if s["tokens"] is not None] + list(rest.values())
    known_fresh = list(fresh_of.values()) + list(rest_fresh.values())
    return {
        "sessions": sessions,
        "artifacts": out_arts + ground,
        "by_agent": by_agent,
        "tokens": sum(known) if known else None,
        "tokens_fresh": sum(known_fresh) if known else None,
        "tokens_by_day": _series(series, today, series_fresh) if known else [],
        "memory": {"exists": mem["exists"], "loads": mem["loads"], "files": files},
        "learnings": learnings,
    }


def _put_days(series: dict[str, int], day_maps: list[dict], total: int, fallback: str, today: str) -> None:
    """Add ``total`` tokens to ``series``: what ``day_maps`` (``{day or None:
    tokens}`` each, the sources the total is made of) date on their days,
    the rest on ``fallback``. A day after today counts as today."""
    dated = 0
    for days in day_maps:
        for d, n in days.items():
            if not d or n <= 0:
                continue
            day = min(d, today)
            series[day] = series.get(day, 0) + n
            dated += n
    rest = total - dated
    if rest > 0:
        day = min(fallback, today)
        series[day] = series.get(day, 0) + rest


def _series(series: dict[str, int], today: str, fresh: dict[str, int] | None = None) -> list[dict]:
    """Every day from the first with tokens to today, in order, each with
    its ``fresh`` share (``fresh``: the same rows' fresh tokens by day, put
    by the same rule, so its days are among ``series``' and none is above
    it)."""
    fresh = fresh or {}
    lit = [d for d, n in series.items() if n > 0]
    if not lit:
        return []
    try:
        day, end = date.fromisoformat(min(lit)), date.fromisoformat(today)
    except ValueError:
        return [{"day": d, "tokens": series[d], "fresh": fresh.get(d, 0)} for d in sorted(series)]
    out = []
    while day <= end:
        k = day.isoformat()
        out.append({"day": k, "tokens": series.get(k, 0), "fresh": fresh.get(k, 0)})
        day += timedelta(days=1)
    return out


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

    ledger_path = ProjectPaths(workspace).ledger_file
    ledger = tok.read_ledger(ledger_path)
    ledger_days = tok.read_ledger_days(ledger_path)
    ledger_fresh = tok.read_ledger_fresh(ledger_path)
    ledger_fresh_days = tok.read_ledger_fresh_days(ledger_path)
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
            # The listed imported sessions are named as members too: one that was
            # opened here holds its native thread as Orbital's worker, and the
            # folder listing then leaves it out as Orbital's own. Its transcript
            # still holds its tokens (the total must not shrink when it opens).
            members = list(project.get("imported_sessions") or []) + [
                {"agent": imp.get("agent"), "native_id": imp.get("native_id")} for imp in imported.values()]
            natives = {(n.agent, n.native_id): n for n in list_native_sessions(
                workspace, members=members or None)}
        except Exception:
            logger.warning("context page: native listing failed", exc_info=True)
            natives = {}
        for sid, imp in imported.items():
            n = natives.get((imp.get("agent"), imp.get("native_id")))
            if n is not None:
                native_paths[sid] = n.path
        if scanner is not None:
            native_written = _native_written(project, workspace, scanner, imported)
    native, native_days, native_fresh, native_fresh_days = tok.native_usage_all(
        [(imported[sid].get("agent"), path) for sid, path in native_paths.items()])

    unfinished = {}
    for u in (left_off or {}).get("unfinished") or []:
        if isinstance(u, dict) and isinstance(u.get("session_id"), str):
            unfinished[u["session_id"]] = {"cause": u.get("cause"), "resets_at": u.get("resets_at")}

    # Which Orbital session ran each worker thread: a worker's ledger rows
    # carry its native thread id, not the session's.
    try:
        from agent_os.onboarding.session_import import orbital_thread_owners
        threads = orbital_thread_owners(workspace)
    except Exception:
        logger.warning("context page: thread records unavailable", exc_info=True)
        threads = {}

    data = build(workspace=workspace, entries=entries, ledger=ledger, native=native,
                 native_paths=native_paths, native_written=native_written,
                 versions=versions, mem=mem, unfinished=unfinished,
                 ledger_days=ledger_days, native_days=native_days, threads=threads,
                 today=tok.today(), found=_found(project, workspace),
                 ledger_fresh=ledger_fresh, ledger_fresh_days=ledger_fresh_days,
                 native_fresh=native_fresh, native_fresh_days=native_fresh_days)
    return {"project": header, **data, "now": _now()}


def _found(project: dict, workspace: str) -> dict[str, str]:
    """The folder's own files (not Quick Tasks' scratch folder)."""
    if project.get("is_scratch"):
        return {}
    try:
        return art.found_files(workspace)
    except Exception:
        logger.warning("context page: folder walk failed", exc_info=True)
        return {}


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
