# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spec 212: several accounts under one agent (Claude Code and Codex).

The user's normal login is the first account and is never written anywhere:
its id is the constant ``"home"``. Every other account is a vendor folder of
its own, ``~/.orbital/accounts/<slug>/<id>``, that the vendor's own variable
(the manifest's ``accounts.home_env``: ``CLAUDE_CONFIG_DIR`` / ``CODEX_HOME``)
points at. The list of added accounts is one plain file,
``~/.orbital/accounts/accounts.json``; it holds no secrets (the vendors keep
the credentials in their own stores).

What lives here:

- :class:`AccountStore`: the list file (atomic writes, additive schema).
- :func:`build_launch_env` / :func:`normal_home_of`: the one way an account's
  environment and the normal home are derived (the engine wraps them as
  ``launch_env`` / ``normal_home``, 7.3).
- :func:`provision`: links, one-way copies and the kept-aside rule (7.4).
  Orbital never moves or deletes a folder under the accounts root and
  deletes no file there; the only renames are settings copies set aside.
- identity reads that never read a token (7.6).
- :func:`decide_account`: rules 1 to 4 of ``effective_account`` (7.2).
- quota keys: ``<slug>`` for ``home`` (today's key), ``<slug>@<id>`` else.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import sys
import threading
import time
import uuid
from contextlib import suppress
from datetime import datetime, timezone
from typing import Callable, Iterable

logger = logging.getLogger(__name__)

HOME = "home"
FILE_NAME = "accounts.json"
FILE_VERSION = 1
KEPT_MARK = ".orbital-kept-"
_TMP_MARK = ".orbital-tmp-"
_WINDOWS = sys.platform == "win32"


def default_accounts_root() -> str:
    """``~/.orbital/accounts`` (Windows ``%USERPROFILE%\\.orbital\\accounts``),
    next to ``sub_agent_config.json``: per-user agent state follows the user,
    so the packaged app and a dev daemon see the same accounts."""
    return os.path.join(os.path.expanduser("~"), ".orbital", "accounts")


def quota_key(slug: str, account: str | None) -> str:
    """The quota store key of ``slug``'s ``account``: the bare slug for
    ``home`` (so today's data and older versions keep working), else
    ``<slug>@<id>``."""
    if not account or account == HOME:
        return slug
    return f"{slug}@{account}"


def split_quota_key(key: str) -> tuple[str, str]:
    """``(slug, account)`` of a quota key (``home`` when it carries none)."""
    slug, sep, account = (key or "").partition("@")
    return slug, (account if sep and account else HOME)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# The list file
# ---------------------------------------------------------------------------

class AccountStore:
    """``<root>/accounts.json``: the added accounts per agent.

    ``{"version": 1, "agents": {slug: {"default": id, "accounts": [row]}}}``,
    a row being ``{id, folder, email, label, plan, org, added_at, copies}``
    (plus ``unverified`` while an exit-0 sign-in is not yet confirmed).
    ``home`` is never written; a missing file, agent or ``default`` all read
    as today (only ``home``). Nothing is written until an account is added,
    so a one-account install never gains a file. Unknown keys are kept on
    rewrite (a newer version's fields survive an older one's write).
    """

    def __init__(self, root: str | None = None) -> None:
        self.root = root or default_accounts_root()
        self._lock = threading.RLock()
        self._cache: tuple[tuple, dict] | None = None

    @property
    def path(self) -> str:
        return os.path.join(self.root, FILE_NAME)

    # -- raw file -------------------------------------------------------

    def _read(self) -> dict:
        path = self.path
        try:
            st = os.stat(path)
        except OSError:
            return {"version": FILE_VERSION, "agents": {}}
        mark = (st.st_mtime_ns, st.st_size)
        with self._lock:
            if self._cache is not None and self._cache[0] == mark:
                return json.loads(json.dumps(self._cache[1]))
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                logger.warning("accounts: ignoring unreadable %s", path, exc_info=True)
                return {"version": FILE_VERSION, "agents": {}}
            if not isinstance(data, dict) or not isinstance(data.get("agents"), dict):
                data = {"version": FILE_VERSION, "agents": {}}
            self._cache = (mark, data)
            return json.loads(json.dumps(data))

    def _write(self, data: dict) -> None:
        from agent_os.utils.atomic_write import atomic_write_text
        data.setdefault("version", FILE_VERSION)
        with self._lock:
            os.makedirs(self.root, exist_ok=True)
            atomic_write_text(self.path, json.dumps(data, ensure_ascii=False, indent=2))
            self._cache = None

    @staticmethod
    def _agent(data: dict, slug: str) -> dict:
        entry = data["agents"].get(slug)
        if not isinstance(entry, dict):
            entry = {}
        rows = entry.get("accounts")
        entry["accounts"] = [r for r in (rows if isinstance(rows, list) else [])
                             if isinstance(r, dict) and isinstance(r.get("id"), str)
                             and r["id"] and r["id"] != HOME
                             and isinstance(r.get("folder"), str) and r["folder"]]
        return entry

    # -- reads ------------------------------------------------------------

    def added(self, slug: str) -> list[dict]:
        """``slug``'s added accounts, in list order (copies)."""
        return [dict(r) for r in self._agent(self._read(), slug)["accounts"]]

    def has_added(self, slug: str) -> bool:
        return bool(self.added(slug))

    def listed_ids(self, slug: str) -> list[str]:
        """``["home", <added ids in list order>]``."""
        return [HOME] + [r["id"] for r in self.added(slug)]

    def default(self, slug: str) -> str:
        """The agent's default account; ``home`` when unset or unlisted."""
        entry = self._agent(self._read(), slug)
        value = entry.get("default")
        ids = {r["id"] for r in entry["accounts"]}
        return value if isinstance(value, str) and value in ids else HOME

    def row(self, slug: str, account: str) -> dict | None:
        for r in self.added(slug):
            if r["id"] == account:
                return r
        return None

    def folder(self, slug: str, account: str) -> str | None:
        row = self.row(slug, account)
        return row["folder"] if row else None

    def slugs(self) -> list[str]:
        return [s for s in self._read()["agents"] if self.added(s)]

    # -- writes -----------------------------------------------------------

    def new_id(self, slug: str) -> str:
        """8 lower-case hex characters, unused by a row or a folder on disk
        (an abandoned sign-in leaves an unlisted folder that is never
        reused)."""
        taken = {r["id"] for r in self.added(slug)}
        while True:
            candidate = secrets.token_hex(4)
            if candidate in taken or candidate == HOME:
                continue
            if os.path.lexists(os.path.join(self.root, slug, candidate)):
                continue
            return candidate

    def folder_for(self, slug: str, account: str) -> str:
        """Built ONCE, at creation; stored and handed verbatim to every
        command afterwards (never rebuilt, never realpathed)."""
        return os.path.join(self.root, slug, account)

    def add(self, slug: str, row: dict) -> dict:
        with self._lock:
            data = self._read()
            entry = self._agent(data, slug)
            entry["accounts"].append(dict(row))
            data["agents"][slug] = entry
            self._write(data)
        return dict(row)

    def update(self, slug: str, account: str, **fields) -> dict | None:
        with self._lock:
            data = self._read()
            entry = self._agent(data, slug)
            for r in entry["accounts"]:
                if r["id"] == account:
                    changed = False
                    for k, v in fields.items():
                        if v is None and k not in r:
                            continue
                        if r.get(k) != v:
                            r[k] = v
                            changed = True
                    if changed:
                        data["agents"][slug] = entry
                        self._write(data)
                    return dict(r)
        return None

    def remove(self, slug: str, account: str) -> str:
        """Drop ``account``'s row (its folder stays where it is). When it was
        the default, the account listed after it becomes the default, or
        ``home`` when it was the last one. Returns the default after."""
        with self._lock:
            data = self._read()
            entry = self._agent(data, slug)
            ids = [r["id"] for r in entry["accounts"]]
            if account not in ids:
                return self.default(slug)
            idx = ids.index(account)
            was_default = entry.get("default") == account
            entry["accounts"] = [r for r in entry["accounts"] if r["id"] != account]
            if was_default:
                rest = [r["id"] for r in entry["accounts"]]
                entry["default"] = rest[idx] if idx < len(rest) else HOME
            if not entry["accounts"]:
                entry["default"] = HOME
            data["agents"][slug] = entry
            self._write(data)
            value = entry.get("default")
            return value if value in [r["id"] for r in entry["accounts"]] else HOME

    def set_default(self, slug: str, account: str) -> str:
        with self._lock:
            data = self._read()
            entry = self._agent(data, slug)
            if account != HOME and account not in [r["id"] for r in entry["accounts"]]:
                raise KeyError(account)
            if entry.get("default", HOME) == account:
                return account
            entry["default"] = account
            data["agents"][slug] = entry
            self._write(data)
            return account


# ---------------------------------------------------------------------------
# Environment (7.3)
# ---------------------------------------------------------------------------

def build_launch_env(base: dict, agent_env: dict | None, home_env: str | None,
                     folder: str | None) -> dict:
    """The environment an agent's command runs with: ``base`` (the daemon's
    ``os.environ``) merged with the spawn's own ``agent_env`` (credentials,
    locate-card variables) — exactly today's spawn env — and, for an added
    account, ``home_env`` set to its stored ``folder``, layered LAST so it
    wins over a locate-card value. ``folder`` None (``home``) adds or removes
    nothing."""
    env = dict(base)
    env.update(agent_env or {})
    if home_env and folder:
        env[home_env] = folder
    return env


def normal_home_of(env: dict, home_env: str, default_home: str) -> str:
    """The normal login's folder: the spawn env's ``home_env`` value (a
    locate card may set it), else the manifest's ``default_home`` expanded."""
    value = env.get(home_env) if home_env else None
    if isinstance(value, str) and value:
        return value
    return os.path.expanduser(default_home)


# ---------------------------------------------------------------------------
# Provisioning (7.4)
# ---------------------------------------------------------------------------

def _make_dir_link(target: str, link: str) -> None:
    """A directory link: a symlink on macOS / Linux, a junction on Windows
    (no privilege needed)."""
    if _WINDOWS:
        import _winapi  # type: ignore[import-not-found]
        _winapi.CreateJunction(target, link)
    else:
        os.symlink(target, link, target_is_directory=True)


def ensure_links(linked: Iterable[str], normal_home: str, folder: str) -> list[str]:
    """Create each missing link ``<folder>/<item> -> <normal_home>/<item>``.

    An entry that already exists in the folder (a link, or anything the
    vendor put there) is left exactly as it is. A missing history directory
    in the normal home is created there empty (the vendor would create it on
    first use): the only thing Orbital ever creates in a normal home.
    Returns the links created."""
    made = []
    os.makedirs(folder, exist_ok=True)
    for item in linked:
        link = os.path.join(folder, item)
        if os.path.lexists(link):
            continue
        target = os.path.join(normal_home, item)
        if not os.path.isdir(target):
            if os.path.lexists(target):
                # A file where a directory is expected: not ours to touch.
                logger.warning("accounts: %s is not a directory; not linking %s",
                               target, link)
                continue
            os.makedirs(target, exist_ok=True)
        try:
            _make_dir_link(target, link)
            made.append(item)
        except OSError:
            logger.warning("accounts: could not link %s -> %s", link, target,
                           exc_info=True)
    return made


def _kept_name(folder: str, name: str, now: float | None = None) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(time.time() if now is None else now))
    base = os.path.join(folder, f"{name}{KEPT_MARK}{stamp}")
    candidate, n = base, 1
    while os.path.lexists(candidate):
        n += 1
        candidate = f"{base}-{n}"
    return candidate


def _read_file(path: str) -> bytes | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        logger.warning("accounts: could not read %s", path, exc_info=True)
        return None


def write_copy(folder: str, name: str, data: bytes) -> None:
    """Put ``data`` at ``<folder>/<name>`` atomically: a temporary file in
    the account folder, then ``os.replace``, so a vendor process never reads
    a half-written file. On failure the old copy is intact and the temporary
    file (Orbital's own, never the vendor's) is removed."""
    dst = os.path.join(folder, name)
    tmp = os.path.join(folder, f".{name}{_TMP_MARK}{uuid.uuid4().hex[:12]}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    except BaseException:
        with suppress(OSError):
            os.remove(tmp)
        raise


def refresh_copies(copied: Iterable[str], normal_home: str, folder: str,
                   copies: dict | None, *, log: Callable[..., None] | None = None
                   ) -> dict:
    """Apply the one-way copy rule to each file; returns the new ``copies``
    (name -> sha256 of the bytes Orbital last put there).

    - normal file present, copy unchanged since Orbital wrote it: replaced
      when the normal file changed;
    - normal file present, copy changed by the vendor: renamed aside to
      ``<name>.orbital-kept-<UTC stamp>``, normal file put in, one log line;
    - normal file present, no copy: put in;
    - normal file absent: the copy (if any) is renamed aside and its hash
      dropped, so the account runs without it as the normal login does.
    Nothing is deleted; the normal home is only read.
    """
    log = log or logger.info
    out = dict(copies or {})
    for name in copied:
        src = _read_file(os.path.join(normal_home, name))
        dst_path = os.path.join(folder, name)
        dst = _read_file(dst_path)
        recorded = out.get(name)
        if src is None:
            if os.path.lexists(dst_path):
                aside = _kept_name(folder, name)
                os.replace(dst_path, aside)
                log("accounts: %s is gone from the normal home; %s set aside as %s",
                    name, dst_path, os.path.basename(aside))
            out.pop(name, None)
            continue
        src_hash = sha256_bytes(src)
        if dst is not None:
            dst_hash = sha256_bytes(dst)
            if dst_hash == src_hash:
                out[name] = src_hash
                continue
            if recorded is None or dst_hash != recorded:
                aside = _kept_name(folder, name)
                os.replace(dst_path, aside)
                log("accounts: %s was changed inside the account folder; kept as %s",
                    dst_path, os.path.basename(aside))
        elif os.path.lexists(dst_path):
            # Not a regular file (a directory or a dangling link the vendor
            # made): set aside rather than replaced in place.
            aside = _kept_name(folder, name)
            os.replace(dst_path, aside)
            log("accounts: %s was not a file; kept as %s", dst_path,
                os.path.basename(aside))
        write_copy(folder, name, src)
        out[name] = src_hash
    return out


def provision(spec, normal_home: str, folder: str, copies: dict | None, *,
              refresh: bool) -> dict:
    """Recreate missing links and, when ``refresh``, apply the copy rule.
    Returns the (possibly unchanged) ``copies``. ``spec`` is the manifest's
    ``accounts`` section."""
    ensure_links(getattr(spec, "linked", None) or [], normal_home, folder)
    if not refresh:
        return dict(copies or {})
    return refresh_copies(getattr(spec, "copied", None) or [], normal_home, folder, copies)


# ---------------------------------------------------------------------------
# Identity (never reads a token)
# ---------------------------------------------------------------------------

def claude_identity(status_stdout: str | None, folder: str | None) -> dict:
    """``{email, label, plan, org}`` of a Claude login (``label`` is a
    display name only, never the email; None when the vendor gives none):
    the status output
    (``claude auth status --json`` carries ``email``, ``orgName`` and
    ``subscriptionType`` on 2.1.337, observed 2026-12-09), then the
    account folder's ``.claude.json`` ``oauthAccount`` (read-only) for the
    display name and anything the status left out. Missing fields are None."""
    out = {"email": None, "label": None, "plan": None, "org": None}
    data = None
    try:
        data = json.loads(status_stdout) if status_stdout else None
    except ValueError:
        lines = (status_stdout or "").strip().splitlines()
        with suppress(ValueError, IndexError):
            data = json.loads(lines[-1])
    if isinstance(data, dict):
        for key, field in (("email", "email"), ("org", "orgName"),
                           ("plan", "subscriptionType")):
            v = data.get(field)
            if isinstance(v, str) and v:
                out[key] = v
    if folder:
        raw = _read_file(os.path.join(folder, ".claude.json"))
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except (ValueError, UnicodeDecodeError):
            parsed = None
        oauth = parsed.get("oauthAccount") if isinstance(parsed, dict) else None
        if isinstance(oauth, dict):
            for key, field in (("email", "emailAddress"), ("label", "displayName"),
                               ("org", "organizationName")):
                v = oauth.get(field)
                if isinstance(v, str) and v and out.get(key) is None:
                    out[key] = v
    return out


def codex_identity(account_read: dict | None) -> dict:
    """``{email, label, plan, org}`` from an ``account/read`` result
    (``{account: {type, email, planType}}``; no workspace id exists)."""
    out = {"email": None, "label": None, "plan": None, "org": None}
    if not isinstance(account_read, dict):
        return out
    acct = account_read.get("account") if isinstance(account_read.get("account"), dict) \
        else account_read
    if isinstance(acct, dict):
        if isinstance(acct.get("email"), str) and acct["email"]:
            out["email"] = acct["email"]
        if isinstance(acct.get("planType"), str) and acct["planType"]:
            out["plan"] = acct["planType"]
    return out


# ---------------------------------------------------------------------------
# effective_account rules 1 to 4 (7.2)
# ---------------------------------------------------------------------------

def decide_account(*, listed: list[str], default: str, recorded: str | None,
                   has_thread: bool, eligible: Callable[[str], bool]) -> str:
    """Which account a session uses for one agent.

    1. no added account: ``home``;
    2. the session's record, when that account is still listed (whatever its
       state: it was the user's choice);
    3. no record, but the session already has a thread with this agent (it
       ran before accounts existed): ``home``;
    4. Orbital's own pick: the default if pick-eligible (signed in and not
       limited with a known future reset), else the first pick-eligible
       account in list order, else the default.
    """
    if len(listed) <= 1:
        return HOME
    if recorded is not None and recorded in listed:
        return recorded
    if recorded is None and has_thread:
        return HOME
    if default in listed and eligible(default):
        return default
    for account in listed:
        if eligible(account):
            return account
    return default if default in listed else HOME
