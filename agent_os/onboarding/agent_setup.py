# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The install command run by the user's own agent (``--project <dir>``).

The agent pastes the website's line; the script installs Orbital, starts it
with its window held back, and prints what this module writes: the agents on
this computer, the projects the Welcome page would bring in by default
(numbered), and the one follow-up line per answer. The agent asks the user
once, then runs that line (``--import all`` / ``except:2,5`` / ``only:1,3`` /
``none``), and Orbital comes forward on the agent's folder. The routes are in
``agent_os.api.routes.onboarding`` (``/onboarding/agent-setup``); this module
is the pure part: the default list, its stable numbering, the choice, and the
words.

The default list is exactly what the Welcome page pre-ticks: the rows of
the importable-projects payload with ``preticked`` set
(``import_scanner.apply_default_ticks``: the projects of the agents' own
lists, else the three most recently active conversation folders). The rest is
counted, never listed. The agent's own
folder is never numbered: it is always brought in, however old.

Numbers are stable: each folder keeps the number it was first printed with,
in a small file in Orbital's data dir, and a later report appends what is
new. So "except 3" means the project the user saw as 3 even when the scan
found more in between.

The text is written for an agent to relay: plain English, no decoration,
nothing about how Orbital does it. The agent translates for the user.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

OFFER_FILE = "agent-setup-offer.json"
_OFFER_VERSION = 1

# Agent names as Orbital's registry spells them (claude-code, codex, ...).
SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
# What may stand in the printed follow-up line as the script's address.
_URL = re.compile(r"^https?://[A-Za-z0-9.:/_~%+-]+$")
DEFAULT_URLS = {"sh": "https://orbital.top/install.sh",
                "powershell": "https://orbital.top/install.ps1"}


def _key(path: str) -> str:
    from agent_os.onboarding.import_scanner import path_key
    return path_key(path)


def short_path(path: str, home: str | None = None) -> str:
    """``~/code/app`` for a folder under the home folder; else as is."""
    home = os.path.normpath(home or os.path.expanduser("~"))
    norm = os.path.normpath(path)
    if _key(norm) == _key(home):
        return "~"
    prefix = home.rstrip(os.sep) + os.sep
    if _key(norm).startswith(_key(prefix)):
        return "~" + os.sep + norm[len(prefix):]
    return norm


# ---------------------------------------------------------------------------
# The list
# ---------------------------------------------------------------------------


def default_rows(importable: dict, workspace: str) -> tuple[list[dict], int, dict | None]:
    """The Welcome page's default ticks, minus the agent's folder.

    Returns ``(rows, more, workspace_group)``: ``rows`` are
    ``{"kind": "folder"|"group", "path", "name", "group_id"}`` in the
    Welcome list's order (folders as ranked, then groups); ``more`` counts
    what Welcome leaves unticked (rows without ``preticked``: folders known
    only from conversations, vaults, groups);
    ``workspace_group`` is a group whose folder is the agent's folder (its
    conversations come in with it)."""
    want = _key(workspace)
    rows: list[dict] = []
    seen: set[str] = set()
    more = 0
    for c in importable.get("candidates") or []:
        path = c.get("path")
        if not isinstance(path, str) or not path or c.get("already_imported"):
            continue
        k = _key(path)
        if k == want:
            continue  # always brought in, never numbered
        if not c.get("preticked"):
            more += 1
            continue
        if k in seen:
            continue
        seen.add(k)
        rows.append({"kind": "folder", "path": path,
                     "name": c.get("name") or os.path.basename(os.path.normpath(path)) or path,
                     "group_id": None})
    workspace_group = None
    for g in importable.get("groups") or []:
        folder = g.get("suggested_folder")
        if not isinstance(folder, str) or not folder:
            more += 1
            continue
        k = _key(folder)
        if k == want:
            workspace_group = workspace_group or {"kind": "group", "path": folder,
                                                  "name": os.path.basename(os.path.normpath(folder)),
                                                  "group_id": g.get("id")}
            continue
        if not g.get("preticked"):
            more += 1
            continue
        if k in seen:
            continue
        seen.add(k)
        rows.append({"kind": "group", "path": folder,
                     "name": os.path.basename(os.path.normpath(folder)) or folder,
                     "group_id": g.get("id")})
    return rows, more, workspace_group


def number_rows(previous: list[dict], rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Give each row its number: the one it was printed with before (same
    folder), else the next free one. Returns ``(listed, stored)``: the rows
    to print, by number, and everything numbered so far (what the file
    keeps, so a number is never reused for another folder)."""
    by_key: dict[str, dict] = {}
    for r in previous:
        if isinstance(r, dict) and isinstance(r.get("n"), int) and isinstance(r.get("path"), str):
            by_key.setdefault(_key(r["path"]), r)
    next_n = max((r["n"] for r in by_key.values()), default=0) + 1
    listed: list[dict] = []
    for row in rows:
        old = by_key.get(_key(row["path"]))
        if old is None:
            numbered = {**row, "n": next_n}
            next_n += 1
        else:
            numbered = {**row, "n": old["n"]}
        by_key[_key(row["path"])] = numbered
        listed.append(numbered)
    listed.sort(key=lambda r: r["n"])
    stored = sorted(by_key.values(), key=lambda r: r["n"])
    return listed, stored


def load_offer(data_dir: str | None) -> dict | None:
    """``{"workspace", "rows"}`` from the last report, or None."""
    if not data_dir:
        return None
    try:
        raw = json.loads((Path(data_dir) / OFFER_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("agent setup: %s unreadable; starting a new list", OFFER_FILE)
        return None
    if not isinstance(raw, dict) or raw.get("version") != _OFFER_VERSION:
        return None
    rows = [r for r in raw.get("rows") or [] if isinstance(r, dict)]
    workspace = raw.get("workspace") if isinstance(raw.get("workspace"), str) else None
    return {"workspace": workspace, "rows": rows, "listed": raw.get("listed") or []}


def save_offer(data_dir: str | None, workspace: str, stored: list[dict],
               listed: list[dict]) -> None:
    if not data_dir:
        return
    path = Path(data_dir) / OFFER_FILE
    tmp = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({
            "version": _OFFER_VERSION, "workspace": workspace, "rows": stored,
            "listed": [r["n"] for r in listed]}, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        logger.warning("agent setup: could not keep the numbered list", exc_info=True)


# ---------------------------------------------------------------------------
# The answer
# ---------------------------------------------------------------------------


def parse_choice(text: str | None) -> tuple[str, list[int]]:
    """``all`` / ``none`` / ``except:2,5`` / ``only:1,3`` (spaces, ``=`` and
    a missing colon tolerated). ValueError on anything else."""
    s = (text or "all").strip().lower()
    m = re.fullmatch(r"(all|none|except|only)(?:\s*[:= ]\s*(.*))?", s)
    if not m:
        raise ValueError(f"not a choice: {text!r}")
    kind, rest = m.group(1), (m.group(2) or "").strip()
    if kind in ("all", "none"):
        if rest:
            raise ValueError(f"{kind} takes no numbers")
        return kind, []
    parts = [p for p in re.split(r"[\s,]+", rest) if p]
    if not parts or not all(p.isdigit() for p in parts):
        raise ValueError(f"{kind} needs project numbers, like {kind}:2,5")
    return kind, sorted({int(p) for p in parts})


def choose(rows: list[dict], kind: str, numbers: list[int]) -> tuple[list[dict], list[int]]:
    """The rows the answer brings in, and the numbers that name none."""
    known = {r["n"] for r in rows}
    unknown = [n for n in numbers if n not in known]
    if kind == "none":
        return [], unknown
    if kind == "only":
        return [r for r in rows if r["n"] in numbers], unknown
    if kind == "except":
        return [r for r in rows if r["n"] not in numbers], unknown
    return list(rows), unknown


# ---------------------------------------------------------------------------
# The words
# ---------------------------------------------------------------------------


def agent_state(entry: dict) -> str | None:
    """welcomeModel.ts ``agentStateOf`` for an installed agent: ready, out
    (signed out), key (takes a key in Orbital's settings) or off (something
    else blocks it). None for one not installed."""
    if not entry.get("installed"):
        return None
    signed_in = bool(entry.get("credentials_configured")) and not entry.get("auth_expired")
    ready = entry.get("ready")
    if (signed_in if ready is None else bool(ready)) and not entry.get("auth_expired"):
        return "ready"
    if not signed_in:
        if entry.get("supports_login") is not False:
            return "out"
        # Signed out of an account Orbital has no sign-in for is not a
        # missing key.
        reason = (entry.get("not_ready") or {}).get("reason")
        return "out" if reason in ("signed_out", "auth_expired") else "key"
    return "off"


def ready_slugs(entries: list[dict]) -> list[str]:
    return [e["slug"] for e in entries if agent_state(e) == "ready"]


def _agents_lines(entries: list[dict]) -> list[str]:
    labels = (("ready", "Ready"), ("out", "Signed out"),
              ("key", "Needs a key in Orbital's settings"), ("off", "Installed, not ready"))
    lines = []
    for state, label in labels:
        names = [f"{e.get('name') or e['slug']} ({e['slug']})" for e in entries
                 if agent_state(e) == state]
        if names:
            lines.append(f"  {label}: {', '.join(names)}")
    if not lines:
        return ["Agents on this computer: none of the agents Orbital works with were found."]
    return ["Agents on this computer:", *lines]


def follow_up(shell: str, url: str | None, choice: str, agent: str | None = None) -> str:
    """The exact line that runs the install script again with the answer."""
    shell = shell if shell in DEFAULT_URLS else "sh"
    url = url if url and _URL.match(url) else DEFAULT_URLS[shell]
    if shell == "powershell":
        agent_part = f"$env:ORBITAL_AGENT='{agent}'; " if agent else ""
        return f"$env:ORBITAL_IMPORT='{choice}'; {agent_part}irm {url} | iex"
    agent_part = f" --agent {agent}" if agent else ""
    return f"curl -fsSL {url} | sh -s -- --import {choice}{agent_part}"


def _agent_hint(shell: str, ready: list[str]) -> str:
    if not ready:
        return ""
    # The example names an agent most likely reading this.
    example = next((s for s in ("claude-code", "codex") if s in ready), ready[0])
    if shell == "powershell":
        how = f"$env:ORBITAL_AGENT='<your name>'; before irm (for example $env:ORBITAL_AGENT='{example}';)"
    else:
        how = f"--agent <your name> at the end (for example --agent {example})"
    return (f"If you are one of the ready agents above, add {how}, "
            "so you are the agent that answers in this folder in Orbital.")


def _row_line(row: dict, home: str | None) -> str:
    return f"  {row['n']}. {row['name']} ({short_path(row['path'], home)})"


def _more_line(more: int) -> str:
    if more <= 0:
        return ""
    why = "known only from past conversations, or an Obsidian vault"
    what = f"1 more that Orbital found but leaves out by default ({why})" \
        if more == 1 else f"{more} more that Orbital found but leaves out by default ({why})"
    return (f"  Not listed: {what}. The user can bring "
            f"{'it' if more == 1 else 'them'} in later from \"Import projects...\" next to "
            "New Project in Orbital's sidebar.")


def report_text(*, agents: list[dict], workspace: str, rows: list[dict], more: int,
                still_scanning: bool, shell: str, url: str | None,
                home: str | None = None) -> str:
    """What the first run prints: findings, the question, the lines."""
    name = os.path.basename(os.path.normpath(workspace)) or workspace
    here = f"{name} ({short_path(workspace, home)})"
    ready = ready_slugs(agents)
    out = ["Orbital is installed and is waiting in the background.", ""]
    out += _agents_lines(agents)
    out.append("")
    if rows:
        out.append("Projects Orbital found in the user's past work with these agents:")
        out.append(f"  Always brought in: {here}, the folder you are working in.")
        out += [_row_line(r, home) for r in rows]
    else:
        out.append(f"Orbital found no other projects in the user's past work. It will bring in {here}, "
                   "the folder you are working in.")
    more_line = _more_line(more)
    if more_line:
        out.append(more_line)
    if still_scanning:
        out.append("  Orbital was still looking when this was printed. Anything it finds later "
                   "can be brought in from \"Import projects...\" in Orbital's sidebar.")
    out.append("")
    hint = _agent_hint(shell, ready)
    if rows:
        n = len(rows) + 1
        ex = [r["n"] for r in rows][:2]
        ex_list = ",".join(str(x) for x in ex)
        ex_words = " and ".join(str(x) for x in ex)
        out.append("Tell the user which agents and projects Orbital found. Then ask one question: "
                   f"bring all {n} projects into Orbital, or leave some out? The default is all of them.")
        out.append("When they answer, run the matching line, with the numbers they named:")
        out.append(f"  All: {follow_up(shell, url, 'all')}")
        out.append(f"  All except {ex_words}: {follow_up(shell, url, 'except:' + ex_list)}")
        out.append(f"  Only {ex_words}: {follow_up(shell, url, 'only:' + ex_list)}")
        out.append(f"  Only this folder: {follow_up(shell, url, 'none')}")
        if hint:
            out.append(hint)
        out.append("Do not run any of these before the user answers. "
                   "Then Orbital's window opens on this folder, ready to use.")
    else:
        out.append("Tell the user which agents Orbital found. There is nothing to ask. "
                   "Run this now to open Orbital on this folder:")
        out.append(f"  {follow_up(shell, url, 'all')}")
        if hint:
            out.append(hint)
    return "\n".join(out)


def scanning_text() -> str:
    return "Orbital is still looking for the user's projects. This can take up to a minute..."


def opened_text(workspace: str, created: bool, home: str | None = None) -> str:
    """Orbital was already set up: no question."""
    name = os.path.basename(os.path.normpath(workspace)) or workspace
    here = f"{name} ({short_path(workspace, home)})"
    if created:
        return f"Orbital is already set up. It added {here} as a project and opened it."
    return f"Orbital is already set up. It opened {here}, which was already one of its projects."


def import_text(*, workspace: str, created: int, already: int, unknown: list[int],
                answering: str | None, answering_name: str | None, asked_agent: str | None,
                pinned: bool, manager_ready: bool, folder_was_project: bool = False,
                closed: list[str] | None = None, home: str | None = None) -> str:
    """What the follow-up run prints."""
    name = os.path.basename(os.path.normpath(workspace)) or workspace
    here = f"{name} ({short_path(workspace, home)})"
    out = []
    if created:
        line = f"Brought {created} project{'s' if created != 1 else ''} into Orbital"
        line += f" ({already} {'was' if already == 1 else 'were'} already there)." if already else "."
    elif already or not closed:
        line = "Nothing new to bring in: those projects were already in Orbital."
    else:
        line = ""
    if line:
        out.append(line)
    if closed:
        out.append(f"Not brought in, because this computer does not let Orbital read "
                   f"{'it' if len(closed) == 1 else 'them'}: "
                   f"{', '.join(short_path(p, home) for p in closed)}. The user can allow Orbital in the "
                   "system's privacy settings, then use \"Import projects...\" in Orbital's sidebar.")
    if unknown:
        nums = ", ".join(str(n) for n in unknown)
        out.append(f"There is no project {nums} on the list, so {'it was' if len(unknown) == 1 else 'they were'} left out.")
    if asked_agent and not pinned:
        why = ("this folder was already a project, and its agent was left as it was"
               if folder_was_project else "it is not a ready agent on this computer")
        out.append(f"--agent {asked_agent} was not used: {why}.")
    if answering:
        who = f"{answering_name or answering} answers there."
    elif manager_ready:
        who = "Orbital's own agent answers there."
    else:
        who = ("No agent is ready yet, so Orbital asks the user to add an API key "
               "or sign in an agent before the first message.")
    out.append(f"Orbital is open on {here}. {who}")
    return "\n".join(out)
