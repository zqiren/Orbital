# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Setup engine — auto-detect, dependency check, and credential resolution.

Reads agent manifests from the registry, probes the system for installed
binaries and satisfied dependencies, and reports what is available.
"""

import concurrent.futures
import contextlib
import copy
import dataclasses
import glob
import hashlib
import inspect
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import threading
import time

from agent_os.agents.manifest import AgentManifest
from agent_os.agents.registry import AgentRegistry
from agent_os.agents.setup_types import AgentSetupStatus, SetupAction
from agent_os.daemon_v2.models import detect_os
from agent_os.telemetry.diagnostics import classify_stderr, error_class_of
from agent_os.utils.subprocess_flags import win_no_window_flags

logger = logging.getLogger(__name__)


# Spec 200: the cached ``check_all()`` sweep never expires by age. A sweep
# launches about 10 agent CLIs (~4.7 s on a busy Mac), and a 60 s expiry ran
# one roughly every minute a session was in use. It is replaced only by an
# event: daemon start (``warm``), the Settings agents page opening, Refresh,
# an install/login (``invalidate_cache``); one agent is re-checked
# (``refresh_agent``) after a change inside Orbital, when its file appeared or
# changed (``notice_file_changes``, at turn start) or when a dispatch to it is
# about to be refused. There is no timer of any length.

# Spec 136: the sweep runs every agent's probes at once on a pool of its own
# (never asyncio's default executor, which the routes' ``to_thread`` work
# shares), so a cold sweep costs the slowest agent instead of the sum.
SWEEP_MAX_WORKERS = 8

# 1202: the web app asks for a check when its window comes back from being
# away (a sign-in changed in a terminal is invisible to every file lookup).
# That ask starts a sweep only when no sweep of any cause finished, and no
# focus check was started, within this many seconds. Enforced here, so several
# windows cannot stack sweeps. Not a timer: nothing runs unless a window asks.
FOCUS_RECHECK_MIN_INTERVAL_SECONDS = 180.0

# The one placeholder in the manifest system, expanded in ``setup.auto_detect``
# entries only. Agents Orbital installs itself land under the daemon's data dir,
# whose location is a runtime fact (dev daemons, the packaged app, and tests all
# differ) and so cannot be written into the read-only bundled manifest.
# ``runtime.command`` and ``runtime.args`` stay strict passthrough.
ORBITAL_DATA_DIR_TOKEN = "${ORBITAL_DATA_DIR}"


class StaleOkView:
    """A ``check_all()`` view for code that takes an engine and calls plain
    ``check_all()`` on the event loop (``resolve_visible_sub_agent_slugs``,
    spec 101). Since spec 200 a filled cache is served by every call; the view
    keeps the turn-start callers explicit about it."""

    def __init__(self, engine) -> None:
        self._engine = engine

    def check_all(self):
        return self._engine.check_all(allow_stale=True)


# What an agent's dispatch prints when its sign-in no longer works. Claude
# Code: "Failed to authenticate. API Error: 401 … authentication_error …
# OAuth token has expired", "OAuth session expired", "… could not be
# refreshed", "Invalid API key · Please run /login". Matched against error
# text only, never against a successful turn's output. ACP agents answer
# "Authentication required[: what to run]"; that phrase also turns up in prose
# about other people's endpoints, so it must open its line.
_AUTH_FAILURE_RE = re.compile(
    r"failed to authenticate"
    r"|authentication_error"
    r"|oauth (?:session|token) (?:has )?expired"
    r"|could not be refreshed"
    r"|please run /login"
    r"|^\s*(?:error:\s*)*authentication required\s*(?:[:.(]|$)",
    re.IGNORECASE | re.MULTILINE,
)


def is_auth_failure_text(text: str | None) -> bool:
    """Whether a failed dispatch's error text says the sign-in is no good."""
    return bool(text) and _AUTH_FAILURE_RE.search(text) is not None


def _json_field(data, path: str):
    """Value at ``path`` in ``data``: a top-level key, or a dotted path.

    ``providers.managed:kimi-code.type`` walks nested dicts one segment at a
    time (segments may contain anything but a dot). Missing or non-dict
    intermediates yield "" so the caller's string comparison simply fails.
    """
    current = data
    for segment in path.split("."):
        if not isinstance(current, dict) or segment not in current:
            return ""
        current = current[segment]
    return current


def _natural_key(path: str) -> list:
    """Sort key that orders ``v9`` < ``v20`` < ``v22`` (lexical would not)."""
    return [int(tok) if tok.isdigit() else tok.lower()
            for tok in re.split(r"(\d+)", path)]


def _mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return 0.0


_RELEASE_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?(?:-([0-9A-Za-z.-]+))?")


def release_key(text: str | None) -> tuple | None:
    """Sort key for the version in ``--version`` output, None without one.

    ``codex-cli 0.171.0-alpha.13`` > ``codex-cli 0.157.1``: the numeric
    release decides first; on an equal release a stable build sorts above
    any pre-release of it, and pre-releases compare part by part (numbers as
    numbers, ``alpha.13`` > ``alpha.2``)."""
    match = _RELEASE_RE.search(text or "")
    if match is None:
        return None
    release = tuple(int(g or 0) for g in match.group(1, 2, 3))
    pre = match.group(4)
    if pre is None:
        return release + ((1,),)
    return release + ((0, tuple((0, int(p), "") if p.isdigit() else (1, 0, p)
                                for p in pre.split(".") if p)),)


def _expand_auto_detect_entry(expanded: str) -> list[str]:
    """Spec 115 D3: an ``auto_detect`` entry containing ``*`` is a glob —
    ``$HOME/.nvm/versions/node/*/bin/codex``. Spec 144: matches come
    newest-modified first, because a folder name (the Codex app's
    ``bin/<hash>/``) says nothing about age; equal times fall back to natural
    name order, so nvm's highest version still wins a tie. Plain entries are
    returned as they are."""
    if "*" not in expanded:
        return [expanded]
    return sorted(glob.glob(expanded),
                  key=lambda p: (_mtime(p), _natural_key(p)), reverse=True)


_daemon_path_lock = threading.Lock()


def _append_to_daemon_path(directory: str) -> None:
    """Append *directory* to ``os.environ["PATH"]`` once (spec 115 D3 rule).

    Appended, never prepended: the user's own PATH order stays authoritative
    for anything it already resolves. Locked: the parallel sweep resolves
    several agents at once, and two read-modify-writes would lose one."""
    if not directory:
        return
    with _daemon_path_lock:
        entries = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        if directory in entries:
            return
        entries.append(directory)
        os.environ["PATH"] = os.pathsep.join(entries)


class _SweepMemo:
    """Answers shared by every agent in one sweep (spec 136 B.2): ten
    manifests ask ``node --version``, and it runs once. Single-flight per
    key, so agents probed in parallel wait for the first ask."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._futures: dict[tuple, concurrent.futures.Future] = {}

    def get(self, key: tuple, compute):
        with self._lock:
            future = self._futures.get(key)
            owner = future is None
            if owner:
                future = concurrent.futures.Future()
                self._futures[key] = future
        if owner:
            try:
                future.set_result(compute())
            except BaseException as exc:  # noqa: BLE001 — handed to every waiter
                future.set_exception(exc)
        return future.result()


def _status_digest(results) -> str:
    """A stable digest of a sweep, to tell a changed result from a repeat."""
    def plain(obj):
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return dataclasses.asdict(obj)
        return getattr(obj, "__dict__", str(obj))
    payload = json.dumps([plain(r) for r in results], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def agent_store_path(store: dict, env: dict | None = None) -> str | None:
    """The file an agent keeps its own credentials in, per the manifest's
    ``agent_store`` — ``$<home_env>/<basename>`` when that variable is set,
    else ``file`` with ``~`` expanded."""
    raw = (store or {}).get("file")
    if not raw:
        return None
    env = os.environ if env is None else env
    home_env = store.get("home_env")
    if home_env and env.get(home_env):
        return os.path.join(env[home_env], os.path.basename(raw))
    return os.path.expanduser(raw)


def agent_store_has(store: dict, env: dict | None = None) -> bool:
    """Whether the agent's own credential store holds a non-empty value at
    ``store["key"]`` (a dotted path into its YAML document).

    Presence only: the value is never returned or logged. Unreadable,
    malformed or absent → False, and the Orbital-held key / env decide.
    """
    key = (store or {}).get("key")
    if not key:
        return False
    return _store_holds_any(_read_agent_store(store, env), [key])


def _read_agent_store(store: dict, env: dict | None = None):
    """The agent's credential document, or None (absent, unreadable,
    malformed). Never logs its contents."""
    path = agent_store_path(store, env)
    if not path or not os.path.isfile(path):
        return None
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception:  # noqa: BLE001 — never surface a parse error with secrets in it
        logger.warning("agent credential store unreadable: %s", path)
        return None


def _store_holds_any(document, paths: list[str]) -> bool:
    """Whether any dotted ``path`` leads to a non-empty string in
    ``document``. A segment may hold ``*`` / ``?`` (fnmatch) to match any
    key at that level: ``records.llm-pi-ai/*.key``."""
    import fnmatch

    def walk(node, parts) -> bool:
        if not parts:
            return isinstance(node, str) and bool(node.strip())
        if not isinstance(node, dict):
            return False
        head, rest = parts[0], parts[1:]
        if any(ch in head for ch in "*?["):
            return any(walk(child, rest) for name, child in node.items()
                       if fnmatch.fnmatchcase(str(name), head))
        return walk(node.get(head), rest)

    return any(walk(document, [p for p in path.split(".") if p])
               for path in paths if path)


def agent_store_env_file(store: dict, env: dict | None = None) -> str | None:
    """The agent's own dotenv fallback (``agent_store.env_file``), in the
    same folder as its credential file, or None when the manifest names none."""
    name = (store or {}).get("env_file")
    path = agent_store_path(store, env)
    if not name or not path:
        return None
    return os.path.join(os.path.dirname(path), name)


def _env_file_has(path: str | None, var: str) -> bool:
    """Whether a dotenv file sets ``var`` to a non-empty value. Presence
    only; a value is never returned or logged."""
    if not path or not var or not os.path.isfile(path):
        return False
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return False
    for line in lines:
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, sep, value = line.partition("=")
        if not sep or name.strip() != var:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if value.strip():
            return True
    return False


def agent_store_satisfies(store: dict, env_var: str | None,
                          env: dict | None = None) -> bool:
    """Whether the agent can run on what it keeps itself, with no key from
    Orbital: the credential at ``key``, any entry ``satisfied_by`` names
    (another provider's key, an account sign-in), or ``env_var`` in its own
    dotenv fallback (``env_file``). File reads only, never the agent."""
    if not store:
        return False
    paths = [store.get("key")] + list(store.get("satisfied_by") or [])
    if _store_holds_any(_read_agent_store(store, env), [p for p in paths if p]):
        return True
    return _env_file_has(agent_store_env_file(store, env), env_var or "")


def invalidate_with_cause(engine, cause: str) -> None:
    """``engine.invalidate_cache(cause=cause)``, or the plain call for an
    engine (a test double) whose ``invalidate_cache`` takes no cause. The
    cause names the sweep that follows in the log (spec 200 §5.6)."""
    invalidate = engine.invalidate_cache
    try:
        takes_cause = "cause" in inspect.signature(invalidate).parameters
    except (TypeError, ValueError):
        takes_cause = False
    if takes_cause:
        invalidate(cause=cause)
    else:
        invalidate()


def spawn_fingerprint(config_dict: dict, params: dict | None) -> str:
    """A digest of everything a spawn is launched with.

    Binary, argv, the env Orbital injects (credentials, locate-card PATH) and
    the agent's Settings params — including UI-only ones such as dsh's model,
    which never reach argv. A live worker whose recorded digest differs from
    the current one was spawned with settings that have since changed (a key
    saved 2026-10-26 never reached the running dsh process). Only the digest
    is kept, so no secret is held beside the adapter.
    """
    payload = json.dumps({
        "command": config_dict.get("command"),
        "args": list(config_dict.get("args") or []),
        "env": dict(sorted((config_dict.get("env") or {}).items())),
        "params": dict(sorted((params or {}).items())),
        # What a rendered file copies from the user's own setup (dsh's
        # providers in DSH Desktop): editing them there rebuilds the worker.
        "composition_inputs": config_dict.get("composition_inputs"),
    }, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SetupEngine:
    """Probes the system for agent readiness based on manifest metadata."""

    def __init__(
        self,
        registry: AgentRegistry,
        credential_store=None,
        sub_agent_config_store=None,
        data_dir: str = "orbital-data",
        card_store=None,
    ) -> None:
        self._registry = registry
        self._credential_store = credential_store
        self._sub_agent_config_store = sub_agent_config_store
        # The user's credential cards (SettingsStore). Read-only here: a
        # ``model_provider`` credential borrows ONE card key for the provider
        # of the agent's configured model.
        self._card_store = card_store
        # Absolutised once: auto_detect probes and the composition renderer
        # both need a path that survives a cwd change mid-daemon.
        self._data_dir = os.path.abspath(data_dir)
        self._resolved_paths: dict[str, str] = {}  # slug -> resolved binary path
        # The locate card (user-chosen location). ``_override_hits`` holds
        # the slugs whose resolved path came from the override;
        # ``_override_missing`` the override path when its file is gone —
        # reported, never silently replaced by a PATH hit (the stale-path
        # bug hid behind exactly that fallback).
        self._override_hits: set[str] = set()
        self._override_missing: dict[str, str] = {}
        # Where each resolved binary came from: {"kind": "override" |
        # "desktop_app" | "path" | "auto_detect" | "check_command", plus
        # "label"/"app_path"/"app_version" for a desktop app}. The card says
        # which copy Orbital drives.
        self._resolved_sources: dict[str, dict] = {}
        # A companion app (setup.companion_apps) found while the agent's CLI
        # is missing: {"label", "app_path", "app_version"}, keyed by slug and
        # rewritten by every check_agent. Never a source — the card only says
        # the app was found and offers the CLI install.
        self._companion_hits: dict[str, dict] = {}
        # ACP handshake verdicts keyed by the binary's identity (path, mtime,
        # size, app version): re-run only when the binary changes, so a
        # status sweep never re-spawns every agent.
        self._handshakes: dict[tuple, dict] = {}
        # In-flight handshakes, one per identity. A sweep starts every ACP
        # agent's handshake up front so they overlap with the other agents'
        # version and auth probes instead of adding ~1-3 s each in series
        # (spec 136: the sweep is already the slow part of Settings).
        self._handshake_futures: dict[tuple, "concurrent.futures.Future"] = {}
        self._handshake_lock = threading.Lock()
        self._sweep_local = threading.local()
        self._handshake_pool: "concurrent.futures.ThreadPoolExecutor | None" = None
        # In-memory cache of the last check_all() result. Tuple of
        # (results, swept_at_monotonic). None when empty or invalidated.
        # Never expires by age (spec 200); ``swept_at`` is informational.
        self._check_all_cache: tuple[list[AgentSetupStatus], float] | None = None
        # Every read-modify-write of ``_check_all_cache`` (the sweep's write,
        # a refused turn's patch, a late handshake verdict, an
        # invalidation) runs under this lock, so no writer's change is
        # overwritten by another's stale copy. Held only around the cache
        # update itself, never around a probe or a listener call.
        self._cache_lock = threading.Lock()
        # Single-flight guard for the probe sweep (spec 101): concurrent cold
        # callers — threaded routes, a stale-serve refresh — wait for ONE
        # sweep instead of each spawning ~13 CLI subprocesses.
        self._probe_lock = threading.Lock()
        # Bumped by invalidate_cache(). A sweep that started before an
        # invalidation may have probed an agent before the install/login
        # finished, so its result is returned to its caller but not cached.
        self._cache_generation = 0
        # Spec 200 §5.6: what the next sweep is for, for its log line.
        # ``invalidate_cache(cause=...)`` sets it; None names it from state
        # ("start" before the first sweep, "invalidated" after).
        self._pending_cause: str | None = None
        self._ever_swept = False
        self._refresh_thread: threading.Thread | None = None
        self._sweep_pool: concurrent.futures.ThreadPoolExecutor | None = None
        # Spec 136 B.3: ``--version`` output keyed by the binary's identity
        # (realpath, mtime, size, app version, the check command and the
        # locate card's PATH). A CLI's version only changes when its file
        # does, so a sweep after the first skips these subprocesses. Kept for
        # the daemon's lifetime; Refresh drops it (``forget_versions``).
        self._version_cache: dict[tuple, str] = {}
        # Spec 144: whether a candidate binary starts, keyed like the version
        # cache, so a sweep launches each copy once per change of its file.
        self._start_checks: dict[tuple, bool] = {}
        # What each successful start check printed, same key: the version a
        # ``binary_choice: newest`` manifest compares its copies by.
        self._start_outputs: dict[tuple, str] = {}
        # Spec 136 B.4: slugs whose binary was not found, with the serial of
        # the sweep that looked. Read inside that same sweep only (the
        # handshake start and the agent's own check both resolve an ACP
        # agent), so a missing agent spawns its check command once per sweep;
        # spec 200: the next sweep, an event, looks afresh, and so does a
        # single-agent check (locate, install done).
        self._resolved_misses: dict[str, int] = {}
        self._sweep_serial = 0
        # Spec 200 §5.4: what each agent's files looked like when its cached
        # status was probed (``_file_mark``), and the turn-start lookup that
        # compares them, single-flight.
        self._file_marks: dict[str, tuple] = {}
        self._file_lookup_thread: threading.Thread | None = None
        # 1202: True while ``refresh_agent`` (one agent, not a sweep) holds
        # the probe lock, so an event asking for a sweep meanwhile queues one
        # behind it instead of being dropped (``_refresh_in_background``).
        self._single_recheck = False
        # Spec 232: agents being updated, with the status they had before. A
        # sweep keeps that entry instead of reading a half-installed CLI.
        self._held_statuses: dict[str, AgentSetupStatus] = {}
        # 1202: when the last focus check was started (``check_on_focus``).
        self._last_focus_check: float | None = None
        # Spec 136 decision 2: the last answer each ``oauth_cli`` probe gave,
        # kept when a later probe times out (Cursor's ``agent status`` hangs
        # several times a day; a timeout used to read as signed out).
        self._auth_verdicts: dict[tuple[str, str], bool] = {}
        # Told when a sweep (or ``refresh_agent``) caches a result that
        # differs from the last one; the app broadcasts it on the WS.
        self._status_listener = None
        self._published_digest: str | None = None
        # Spec 113: what the last ``oauth_cli`` auth probe for a slug came
        # back with — exit code, exception class, stderr category, duration —
        # so a dispatch refused for "not signed in" can carry structured
        # diagnostics without re-running the probe. Enums and ints only.
        self._last_auth_probe: dict[str, dict] = {}
        # Slugs whose last dispatch failed with an authentication error
        # (see ``note_auth_failure``). In-memory: a restart forgets it, and
        # the next failing dispatch records it again.
        self._auth_failures: set[str] = set()
        # The agent's own words for the record above, when it gave any.
        self._auth_failure_details: dict[str, str] = {}
        # What an agent whose manifest names a ``session_check`` last said
        # about its sign-in, on the handshake's process: slug -> (binary
        # identity, signed in, its words). Only an explicit answer is kept,
        # so a timeout leaves the previous one standing.
        self._sign_in_answers: dict[str, tuple[tuple, bool, str | None]] = {}
        # Slugs whose last turn its vendor refused with a reason the
        # manifest declares (``runtime.refusal_patterns``), with the
        # vendor's words: {"reason", "detail"} (see ``note_refusal``).
        # In memory, like the record above.
        self._refusals: dict[str, dict] = {}
        # Spec 212: the added accounts (agent_accounts.AccountStore; None =
        # every agent has one login, exactly as before). The normal login
        # (``home``) keeps the records above; an added account's sign-in
        # verdict, expired-sign-in record and last probe time live here,
        # keyed ``(slug, account_id)``.
        self._accounts = None
        self._account_verdicts: dict[tuple[str, str], bool] = {}
        self._account_failures: set[tuple[str, str]] = set()
        self._account_probed_at: dict[tuple[str, str], float] = {}
        self._account_lock = threading.Lock()
        self._home_status_stdout: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Spec 212: several accounts under one agent
    # ------------------------------------------------------------------

    def set_accounts_store(self, store) -> None:
        self._accounts = store

    @property
    def accounts_store(self):
        return self._accounts

    def account_spec(self, slug: str):
        """The manifest's ``accounts`` section, or None (one login)."""
        from agent_os.agents.manifest import ManifestAccounts
        try:
            manifest = self._registry.get(slug)
        except Exception:  # noqa: BLE001
            return None
        spec = getattr(manifest, "accounts", None) if manifest is not None else None
        return spec if isinstance(spec, ManifestAccounts) else None

    def added_accounts(self, slug: str) -> list[dict]:
        """``slug``'s added accounts (rows), [] when it supports none."""
        if self._accounts is None or self.account_spec(slug) is None:
            return []
        try:
            return self._accounts.added(slug)
        except Exception:  # noqa: BLE001 — an unreadable list is no list
            logger.warning("accounts: list read failed for %s", slug, exc_info=True)
            return []

    def listed_accounts(self, slug: str) -> list[str]:
        return ["home"] + [r["id"] for r in self.added_accounts(slug)]

    def default_account(self, slug: str) -> str:
        if not self.added_accounts(slug):
            return "home"
        return self._accounts.default(slug)

    def agent_env(self, slug: str) -> dict[str, str]:
        """What a spawn of ``slug`` adds to the daemon env (``_spawn_env``)."""
        manifest = self._registry.get(slug)
        if manifest is None:
            raise ValueError(f"Unknown agent: {slug}")
        return self._spawn_env(manifest)

    def launch_env(self, slug: str, account: str = "home") -> dict[str, str]:
        """Spec 212 §7.3: THE environment for any command of ``slug``'s
        ``account`` (sign-in, status, logout, identity, model and usage
        probes): the daemon's ``os.environ`` merged with the spawn's own
        variables — exactly what a spawn gets today — and, for an added
        account, the manifest's ``home_env`` set to its stored folder, last.
        Computed per call (the locate card can change)."""
        from agent_os.daemon_v2.agent_accounts import build_launch_env
        spec = self.account_spec(slug)
        folder = None
        if account and account != "home" and spec is not None and self._accounts is not None:
            folder = self._accounts.folder(slug, account)
            if folder is None:
                raise KeyError(account)
        return build_launch_env(os.environ, self.agent_env(slug),
                                spec.home_env if spec is not None else None, folder)

    def normal_home(self, slug: str) -> str | None:
        """The normal login's folder: the spawn env's ``home_env`` (a locate
        card's ``CLAUDE_CONFIG_DIR`` / ``CODEX_HOME``), else the manifest's
        ``default_home``. None for an agent without an accounts section."""
        from agent_os.daemon_v2.agent_accounts import normal_home_of
        spec = self.account_spec(slug)
        if spec is None:
            return None
        return normal_home_of(self.launch_env(slug, "home"), spec.home_env,
                              spec.default_home)

    def account_home(self, slug: str, account: str) -> str | None:
        """The vendor folder ``account`` runs in: the stored folder of an
        added account, the normal home for ``home``."""
        if account and account != "home":
            return self._accounts.folder(slug, account) if self._accounts else None
        return self.normal_home(slug)

    def _home_signed_in(self, slug: str) -> bool | None:
        status = self.cached_status(slug)
        if status is None:
            return None
        return bool(getattr(status, "installed", False)
                    and getattr(status, "credentials_configured", False) is True
                    and getattr(status, "auth_expired", False) is not True)

    def account_signed_in(self, slug: str, account: str) -> bool:
        """The readiness fact for one account (7.6): its CLI says signed in
        and no turn has since failed on its sign-in. Unknown reads False.
        Never probes."""
        if not account or account == "home":
            return self._home_signed_in(slug) is True
        key = (slug, account)
        return (self._account_verdicts.get(key) is True
                and key not in self._account_failures)

    def account_facts(self, slug: str, *, home_signed_in: bool | None = None,
                      home_expired: bool | None = None) -> list[dict] | None:
        """Per-account sign-in facts for the status (None with no added
        account): ``[{id, signed_in, auth_expired, unverified}]``, ``home``
        first. ``signed_in`` is the CLI's own verdict (None = not probed
        yet); ``auth_expired`` a turn failed on it since."""
        rows = self.added_accounts(slug)
        if not rows:
            return None
        if home_signed_in is None or home_expired is None:
            status = self.cached_status(slug)
            home_signed_in = bool(getattr(status, "credentials_configured", False)) \
                if status is not None else None
            home_expired = slug in self._auth_failures
        facts = [{"id": "home", "signed_in": home_signed_in,
                  "auth_expired": bool(home_signed_in and home_expired),
                  "unverified": False}]
        for row in rows:
            key = (slug, row["id"])
            verdict = self._account_verdicts.get(key)
            facts.append({"id": row["id"], "signed_in": verdict,
                          "auth_expired": bool(verdict and key in self._account_failures),
                          "unverified": bool(row.get("unverified"))})
        return facts

    def probe_account(self, slug: str, account: str, *,
                      binary: str | None = None) -> bool | None:
        """Run ``slug``'s sign-in status command for one ADDED account, with
        that account's ``launch_env``, and remember the verdict (None = the
        probe gave no answer; the last one is kept). A signed-in verdict
        also refreshes the row's display identity (never a token) and
        clears its unverified mark. ``home`` is probed by ``check_agent``."""
        manifest = self._registry.get(slug)
        spec = self.account_spec(slug)
        if spec is None or not account or account == "home" or self._accounts is None:
            return None
        row = self._accounts.row(slug, account)
        if row is None:
            return None
        if binary is None:
            binary = self.resolve_binary(manifest)
        if binary is None:
            return None
        try:
            env = self.launch_env(slug, account)
        except (KeyError, ValueError):
            return None
        verdict: bool | None = None
        stdout = None
        for cred in manifest.setup.credentials:
            if not cred.required or cred.type != "oauth_cli" or not cred.check_command:
                continue
            capture: dict = {}
            verdict = self._cli_auth_verdict(
                cred, manifest.runtime.command, binary,
                slug=f"{slug}@{account}", env=env, capture=capture)
            stdout = capture.get("stdout")
            break
        key = (slug, account)
        with self._account_lock:
            self._account_probed_at[key] = time.monotonic()
            if verdict is not None:
                self._account_verdicts[key] = verdict
                if verdict is False:
                    self._account_failures.discard(key)
        if verdict is True:
            self._refresh_identity(manifest, spec, account, row, binary, env, stdout)
        return verdict

    def _refresh_identity(self, manifest, spec, account: str, row: dict,
                          binary: str, env: dict, stdout: str | None) -> None:
        from agent_os.daemon_v2 import agent_accounts as aa
        try:
            if spec.identity == "claude-config":
                ident = aa.claude_identity(stdout, row.get("folder"))
            elif spec.identity == "codex-app-server":
                if row.get("email") and not row.get("unverified"):
                    return
                import asyncio as _asyncio
                from agent_os.agent.transports.codex_transport import fetch_codex_account
                ident = aa.codex_identity(_asyncio.run(fetch_codex_account(binary, env=env)))
            else:
                ident = {}
            fields = {k: v for k, v in ident.items() if v}
            fields["unverified"] = False if row.get("unverified") else None
            self._accounts.update(manifest.slug, account, **fields)
        except Exception:  # noqa: BLE001 — display data only
            logger.warning("accounts: identity read failed for %s@%s",
                           manifest.slug, account, exc_info=True)

    def account_verdict(self, slug: str, account: str) -> bool | None:
        """An added account's last sign-in verdict (None = not probed)."""
        return self._account_verdicts.get((slug, account))

    def account_expired(self, slug: str, account: str) -> bool:
        return (slug, account) in self._account_failures

    def home_status_stdout(self, slug: str) -> str | None:
        """What the normal login's last status probe printed (Claude's
        carries the email; kept in memory only)."""
        return self._home_status_stdout.get(slug)

    def patch_account_facts(self, slug: str) -> None:
        """Re-read the per-account facts into the cached sweep entry (an
        account was added, removed, probed, or became the default)."""
        self._patch_auth_record(slug)

    def account_probed_recently(self, slug: str, account: str, within: float) -> bool:
        at = self._account_probed_at.get((slug, account))
        return at is not None and time.monotonic() - at < within

    def forget_account(self, slug: str, account: str) -> None:
        """Drop an account's in-memory records (signed out, removed, or
        signed in again: the next probe speaks for it)."""
        key = (slug, account)
        with self._account_lock:
            self._account_verdicts.pop(key, None)
            self._account_failures.discard(key)
            self._account_probed_at.pop(key, None)

    def _sweep_accounts(self, manifest, binary: str | None, *, home_ok: bool) -> None:
        """Spec 212 §7.6: the sweep probes the default account first; only
        if it reads signed out does it probe the others in list order until
        one reads signed in. With a healthy default the sweep costs what it
        cost before. ``home`` was already probed by ``check_agent``."""
        rows = self.added_accounts(manifest.slug)
        if not rows or binary is None:
            return
        default = self._accounts.default(manifest.slug)
        ok = home_ok
        if default != "home":
            ok = self.probe_account(manifest.slug, default, binary=binary) is True
        if ok:
            return
        for row in rows:
            if row["id"] == default:
                continue
            if self.probe_account(manifest.slug, row["id"], binary=binary) is True:
                return

    # ------------------------------------------------------------------
    # Expired sign-in record (1018 bench item 9)
    # ------------------------------------------------------------------

    def note_auth_failure(self, slug: str, text: str | None,
                          account: str = "home", *,
                          detail: str | None = None) -> bool:
        """Record that ``slug``'s dispatch failed with an authentication
        error, when ``text`` says so. Returns whether it was recorded.

        The ``oauth_cli`` probe reads the CLI's local token file, so an
        expired token still probes as signed in; the failed dispatch is the
        only evidence, and no network call is added to the probe. Drops the
        cached sweep so the card turns on its next read.

        ``detail``: the agent's own words, for the card. An agent that can be
        asked about its sign-in (``session_check``) is asked at once, on a
        thread: its "signed out" replaces this record, so a later sign-in in
        a terminal is seen by the next check.
        """
        if not is_auth_failure_text(text):
            return False
        if account and account != "home":
            key = (slug, account)
            if key not in self._account_failures:
                self._account_failures.add(key)
                self._patch_auth_record(slug)
                logger.info("%s@%s: dispatch failed with an authentication "
                            "error; marking that account's sign-in as expired",
                            slug, account)
            return True
        if slug not in self._auth_failures:
            self._auth_failures.add(slug)
            if detail:
                self._auth_failure_details[slug] = detail[: self._REFUSAL_DETAIL_CHARS]
            self._patch_auth_record(slug)
            logger.info("%s: dispatch failed with an authentication error; "
                        "marking its sign-in as expired", slug)
            if self._session_check_cred(self._registry.get(slug)) is not None:
                threading.Thread(target=self._confirm_auth_failure, args=(slug,),
                                 name=f"sign-in-check-{slug}", daemon=True).start()
        return True

    def _confirm_auth_failure(self, slug: str) -> None:
        try:
            self.refresh_agent(slug, cause="auth_failed")
        except Exception:  # noqa: BLE001 — the record stands on its own
            logger.warning("sign-in check failed for %s", slug, exc_info=True)

    def refuses_offline_now(self, slug: str) -> bool:
        """Whether ``slug`` is an agent that says "Authentication required"
        when it cannot reach its vendor (``session_check_host``: Copilot), and
        it cannot right now: its refusal then says nothing about the sign-in.
        Opens a connection; never call it on the event loop."""
        from agent_os.agents.handshake import host_reachable
        cred = self._session_check_cred(self._registry.get(slug))
        host = cred.session_check_host if cred is not None else ""
        return bool(host) and not host_reachable(host)

    def forget_auth_failures(self) -> None:
        """The user's "Check again" (POST …/refresh): they may have signed in
        from a terminal, which most probes cannot see. The next refused start
        or turn records it again. Called before the refresh re-runs the
        sweep, so nothing is patched here."""
        self._auth_failures.clear()
        self._auth_failure_details.clear()
        self._account_failures.clear()

    def clear_auth_failure(self, slug: str, account: str = "home") -> None:
        """Forget the expired-sign-in record: a turn succeeded, a login was
        confirmed, or the user logged out."""
        if account and account != "home":
            if (slug, account) in self._account_failures:
                self._account_failures.discard((slug, account))
                self._patch_auth_record(slug)
            return
        if slug in self._auth_failures:
            self._drop_auth_failure(slug)
            self._patch_auth_record(slug)

    def _drop_auth_failure(self, slug: str) -> None:
        self._auth_failures.discard(slug)
        self._auth_failure_details.pop(slug, None)

    def _refusal_for(self, slug: str, installed: bool, creds_ok: bool) -> dict | None:
        """The refused-turn record as the status carries it: only on an
        installed, signed-in agent (a copy, so the cache never aliases it)."""
        record = self._refusals.get(slug)
        if record is None or not installed or not creds_ok:
            return None
        return dict(record)

    def _patch_auth_record(self, slug: str) -> None:
        """Turn the cached entry's ``auth_expired`` (and ``refusal``) to
        match the records.

        The record changes nothing a probe reads, so the sweep is patched
        instead of dropped (a dropped sweep re-probes every agent on the next
        Settings read). A sweep in flight may already have read the old
        record: then drop it, as before, so its result is not cached.
        """
        if self._probe_lock.locked():
            self.invalidate_cache()
            return
        with self._cache_lock:
            cached = self._check_all_cache
            if cached is None:
                return
            results = []
            for status in cached[0]:
                if getattr(status, "slug", None) == slug:
                    status = copy.copy(status)
                    status.auth_expired = bool(
                        getattr(status, "installed", False)
                        and getattr(status, "credentials_configured", False)
                        and slug in self._auth_failures)
                    status.sign_in_detail = self._sign_in_detail(
                        slug, creds_ok=bool(getattr(status, "credentials_configured", False)))
                    status.refusal = self._refusal_for(
                        slug, getattr(status, "installed", False),
                        getattr(status, "credentials_configured", False))
                    if getattr(status, "installed", False):
                        status.accounts = self.account_facts(
                            slug, home_signed_in=bool(getattr(status, "credentials_configured", False)),
                            home_expired=slug in self._auth_failures)
                results.append(status)
            self._check_all_cache = (results, cached[1])
        self._publish(results)

    def auth_expired(self, slug: str) -> bool:
        return slug in self._auth_failures

    # ------------------------------------------------------------------
    # Refused-turn record (2026-11-25, honest status)
    # ------------------------------------------------------------------

    _REFUSAL_DETAIL_CHARS = 500

    def note_refusal(self, slug: str, reason: str | None, text: str | None) -> bool:
        """Record that ``slug``'s turn was refused by its vendor for
        ``reason``, when its manifest declares that reason in
        ``runtime.refusal_patterns`` (a region refusal: the probe lists
        models from a refused region, so the refused turn is the only
        evidence). Any other reason (``usage_limit`` has its own store) is
        ignored. Returns whether it was recorded. The cached sweep is
        patched, so the status turns on its next read and the change is
        announced."""
        if not isinstance(reason, str) or not reason:
            return False
        manifest = self._registry.get(slug)
        declared = {p.get("reason") for p in
                    (getattr(getattr(manifest, "runtime", None), "refusal_patterns", None) or [])
                    if isinstance(p, dict)}
        if reason not in declared:
            return False
        detail = " ".join((text or "").split())[: self._REFUSAL_DETAIL_CHARS] or None
        record = {"reason": reason, "detail": detail}
        if self._refusals.get(slug) != record:
            self._refusals[slug] = record
            self._patch_auth_record(slug)
            logger.info("%s: a turn was refused (%s); the agent reads not ready "
                        "until a turn succeeds or the user checks again", slug, reason)
        return True

    def clear_refusal(self, slug: str) -> None:
        """Forget the refused-turn record: a turn succeeded, or the sign-in
        changed."""
        if self._refusals.pop(slug, None) is not None:
            self._patch_auth_record(slug)

    def forget_refusals(self) -> None:
        """The user's "Check again" (POST …/refresh): something may have
        changed (a VPN), and only the next turn can tell. Called before the
        refresh drops and re-runs the sweep, so nothing is patched here."""
        self._refusals.clear()

    def set_sub_agent_config_store(self, store) -> None:
        """Late-bind the sub-agent config store (called by app factory)."""
        self._sub_agent_config_store = store

    @property
    def data_dir(self) -> str:
        """Absolute path of the daemon's data dir (where agents are installed)."""
        return self._data_dir

    @property
    def sub_agent_config_store(self):
        """The bound sub-agent config store, or None."""
        return self._sub_agent_config_store

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_agent(self, slug: str, *,
                    handshake_wait: float | None = None) -> AgentSetupStatus:
        """Full read-only status check for one agent.

        ``handshake_wait``: how long to wait for an ACP agent's handshake
        verdict when none is cached — None waits for it (a single-agent
        check, the user's Refresh); the routine sweep passes 0 and reports a
        pending handshake as "unknown" rather than stall Settings.
        """
        held = self._held_statuses.get(slug)
        if held is not None:
            return held
        manifest = self._registry.get(slug)
        if manifest is None:
            raise ValueError(f"Unknown agent: {slug}")

        # Built-in agents are always installed
        if manifest.runtime.adapter == "built_in":
            return AgentSetupStatus(
                slug=manifest.slug,
                name=manifest.name,
                installed=True,
                binary_path=None,
                version=manifest.version,
                dependencies_met=True,
                missing_dependencies=[],
                credentials_configured=True,
                missing_credentials=[],
                setup_actions=[],
            )

        # Resolve binary
        binary = self.resolve_binary(manifest)
        installed = binary is not None
        override = self._override_for(manifest.slug)
        override_missing = manifest.slug in self._override_missing
        override_path = (self._override_missing.get(manifest.slug)
                         or (override["binary"] if override and manifest.slug in self._override_hits
                             else None))

        # Check version via check_command
        version = None
        if installed and manifest.setup.check_command:
            cmd = self._substitute_binary(manifest.setup.check_command, manifest.runtime.command, binary)
            check_env = (self._override_env(override)
                         if manifest.slug in self._override_hits else None)
            version = self._version_for(manifest.slug, binary, cmd, check_env)

        # Spec 116 D1/D4: the manifest's version floor, checked offline
        # against the version just read. No version → no floor (the agent
        # is simply not installed, or its CLI could not answer).
        min_version = manifest.setup.min_version
        update_needed = self._below_floor(installed, version, min_version)

        # Dependencies
        deps_met, missing_deps = self.check_dependencies(manifest)

        # ACP agents: does the binary actually speak the protocol? Before the
        # credentials: the same process answers for the sign-in of an agent
        # that declares a ``session_check``.
        if handshake_wait is None:
            handshake_wait = getattr(self._sweep_local, "handshake_wait", None)
        handshake = (self._handshake_for(manifest, binary, wait=handshake_wait)
                     if installed else None)

        # Credentials. A CLI that is not installed is not probed: the bare
        # command can only fail, and it logged an "auth probe failed" WARNING
        # per absent agent on every sweep (1018 bench item 9).
        missing_creds, credential_state = self._evaluate_credentials(
            manifest, binary, probe_cli_auth=installed)
        creds_ok = not missing_creds

        # A dispatch already failed with an authentication error. A probe
        # that now says signed-out supersedes the record (that state speaks
        # for itself, and a later sign-in must read as signed in); one that
        # still says signed in cannot see the expiry, so it does not clear it.
        if manifest.slug in self._auth_failures and installed and not creds_ok:
            # Discarded, not ``clear_auth_failure``: this status is the one
            # being built, so there is no cached entry to patch.
            self._drop_auth_failure(manifest.slug)
        auth_expired = installed and creds_ok and manifest.slug in self._auth_failures
        # A refused turn: kept across re-probes (the probe cannot see it). A
        # probe that says signed out drops it, as above: the next sign-in may
        # be another account.
        if manifest.slug in self._refusals and installed and not creds_ok:
            self._refusals.pop(manifest.slug, None)
        refusal = self._refusal_for(manifest.slug, installed, creds_ok)

        # Spec 212: the added accounts' sign-in facts (default first; the
        # others only while the default reads signed out).
        account_facts = None
        if installed and self.added_accounts(manifest.slug):
            self._sweep_accounts(manifest, binary, home_ok=creds_ok)
            account_facts = self.account_facts(
                manifest.slug, home_signed_in=creds_ok,
                home_expired=manifest.slug in self._auth_failures)

        # Build setup actions
        actions = self._build_actions(manifest, installed, missing_deps, missing_creds,
                                      update_needed=update_needed)

        # The vendor's desktop app without its CLI: looked for only while the
        # CLI is missing, and never part of ``installed``.
        companion = None if installed else self._find_companion(manifest)
        if companion is None:
            self._companion_hits.pop(manifest.slug, None)
        else:
            self._companion_hits[manifest.slug] = companion

        return AgentSetupStatus(
            slug=manifest.slug,
            name=manifest.name,
            installed=installed,
            binary_path=binary,
            version=version,
            dependencies_met=deps_met,
            missing_dependencies=missing_deps,
            credentials_configured=creds_ok,
            missing_credentials=missing_creds,
            setup_actions=actions,
            credential_state=credential_state,
            update_needed=update_needed,
            min_version=min_version,
            auth_expired=auth_expired,
            override_path=override_path,
            override_missing=override_missing,
            source=self.resolved_source(manifest.slug) if installed else None,
            handshake=handshake,
            refusal=refusal,
            accounts=account_facts,
            sign_in_detail=(self._sign_in_detail(manifest.slug, creds_ok=creds_ok)
                            if installed else None),
        )

    def _version_for(self, slug: str, binary: str, cmd: str,
                     check_env: dict[str, str] | None) -> str | None:
        """The version check's output, cached by binary identity (B.3).

        Keyed on the realpath's stat (npm, Homebrew and the claude installer
        replace the file or repoint its symlink on update), the desktop app's
        own version (its launcher script never changes), the command, and the
        locate card's PATH. A failed check is not cached: it is asked again
        next sweep.
        """
        key = self._version_key(slug, binary, cmd, check_env)
        if key is not None:
            cached = self._version_cache.get(key)
            if cached is not None:
                return cached
        # Positional-only when there is nothing to add: test seams stub
        # this method with a one-argument callable.
        version = (self._run_check_command(cmd, env=check_env)
                   if check_env is not None else self._run_check_command(cmd))
        if version is not None:
            version = self._version_line(version)
        if key is not None and version is not None:
            self._version_cache[key] = version
        return version

    def _version_key(self, slug: str, binary: str, cmd: str,
                     check_env: dict[str, str] | None) -> tuple | None:
        try:
            real = os.path.realpath(binary)
            st = os.stat(real)
        except OSError:
            return None
        source = self._resolved_sources.get(slug) or {}
        return (slug, real, st.st_mtime_ns, st.st_size, source.get("app_version"),
                cmd, (check_env or {}).get("PATH"))

    def forget_versions(self) -> None:
        """Drop every cached version answer — the user's Refresh."""
        self._version_cache.clear()
        self._start_checks.clear()
        self._start_outputs.clear()

    def _starts(self, manifest: AgentManifest, binary: str, *,
                check_env: dict[str, str] | None = None,
                extra_dir: str | None = None) -> bool:
        """Spec 144: does this candidate launch? Its manifest's version check
        (``<binary> --version`` without one), no stdin, 5 s. Only the copy
        about to be chosen is asked, once per file identity: the answer is
        cached, and a success seeds the version cache so ``check_agent`` does
        not launch it a second time. Sign-in and models are not asked.

        A timeout counts as a start: the process is there, merely slow (a
        cold Windows start, an antivirus scan of a freshly updated exe), and
        skipping it would swap the new build for an old one.

        ``check_env`` is the locate card's env (the version check's own);
        ``extra_dir`` a directory the caller appends to the daemon PATH on
        acceptance (an npm shim needs its ``node`` beside it).
        """
        check = manifest.setup.check_command or ""
        cmd, version_key = self._start_cmd_and_key(manifest, binary, check_env)
        if version_key is None:
            return False
        key = version_key + (extra_dir,)
        cached = self._start_checks.get(key)
        if cached is not None:
            return cached
        run_env = check_env
        if extra_dir and run_env is None:
            run_env = dict(os.environ)
            run_env["PATH"] = os.pathsep.join(
                p for p in (run_env.get("PATH", ""), extra_dir) if p)
        output = None
        try:
            result = subprocess.run(
                cmd, shell=True, stdin=subprocess.DEVNULL, capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=5,
                env=run_env, creationflags=win_no_window_flags(),
            )
            ok = result.returncode == 0
            output = (result.stdout or "").strip() if ok else None
            if not ok:
                logger.info("%s: %s does not start (exit %s): %s", manifest.slug,
                            binary, result.returncode,
                            ((result.stderr or result.stdout or "").strip()
                             .splitlines() or [""])[-1][:200])
        except subprocess.TimeoutExpired:
            ok = True
        except OSError as exc:
            ok = False
            logger.info("%s: %s does not start: %s", manifest.slug, binary, exc)
        self._start_checks[key] = ok
        if output:
            self._start_outputs[key] = output
        if output and check:
            self._version_cache[version_key] = self._version_line(output)
        return ok

    def _start_cmd_and_key(self, manifest: AgentManifest, binary: str,
                           check_env: dict[str, str] | None) -> tuple[str, tuple | None]:
        """The start check's command line and its version-cache key."""
        command = manifest.runtime.command
        check = manifest.setup.check_command or ""
        if check and command and (check == command or check.startswith(command + " ")):
            cmd = self._substitute_binary(check, command, binary)
        else:
            cmd = (f'"{binary}"' if " " in binary else binary) + " --version"
        return cmd, self._version_key(manifest.slug, binary, cmd, check_env)

    def _start_output(self, manifest: AgentManifest, binary: str,
                      extra_dir: str | None = None) -> str | None:
        """What the cached start check of ``binary`` printed (its version
        line), None when it printed nothing or timed out. Never launches."""
        _cmd, version_key = self._start_cmd_and_key(manifest, binary, None)
        if version_key is None:
            return None
        output = self._start_outputs.get(version_key + (extra_dir,))
        return self._version_line(output) if output else None

    def _accept(self, manifest: AgentManifest, path: str, source: dict, *,
                check_env: dict[str, str] | None = None,
                extra_dir: str | None = None) -> bool:
        """Pin ``path`` if it starts (spec 144); otherwise leave no pin."""
        self._pin(manifest.slug, path, source)  # the version key reads the source
        if self._starts(manifest, path, check_env=check_env, extra_dir=extra_dir):
            return True
        self._resolved_paths.pop(manifest.slug, None)
        self._resolved_sources.pop(manifest.slug, None)
        return False

    # ------------------------------------------------------------------
    # ACP handshake (readiness verdict)
    # ------------------------------------------------------------------

    def _handshake_for(self, manifest: AgentManifest, binary: str, *,
                       wait: float | None = None) -> dict | None:
        """The ``initialize`` verdict for an ACP agent, cached per binary
        identity. None for agents on other transports."""
        if getattr(manifest.runtime, "transport", "") != "acp-sdk":
            return None
        import concurrent.futures

        asks = self._session_check_cred(manifest) is not None
        if asks and not getattr(self._sweep_local, "in_sweep", False):
            # A single-agent check follows a change (a login) or decides a
            # dispatch: an answer already on its way may predate that, so let
            # it finish and ask again.
            with self._handshake_lock:
                earlier = self._handshake_futures.get(
                    self._binary_identity(manifest.slug, binary))
            if earlier is not None:
                concurrent.futures.wait([earlier], timeout=wait)
            future = self._handshake_future(manifest, binary, ask_again=True)
        else:
            future = self._handshake_future(manifest, binary)
        try:
            return dict(future.result(timeout=wait))
        except concurrent.futures.TimeoutError:
            with self._handshake_lock:
                known = self._handshakes.get(self._binary_identity(manifest.slug, binary))
            if known is not None:
                # Only the sign-in is being asked again; that answer is
                # patched in when it lands.
                return dict(known)
            # Still running: unknown never blocks, and the verdict is patched
            # into the cached sweep when it lands (_run_handshake_inner).
            return {"state": "unknown", "detail": None, "pending": True,
                    "agent_name": None, "agent_version": None}
        except Exception:  # noqa: BLE001 — a crashed probe is "unknown", never "failed"
            logger.warning("handshake probe crashed for %s", manifest.slug, exc_info=True)
            return {"state": "unknown", "detail": None,
                    "agent_name": None, "agent_version": None}

    def _start_handshakes(self) -> None:
        """Start the handshake of every installed ACP agent whose verdict is
        not cached, so the sweep only waits for the slowest of them. An agent
        with a ``session_check`` is asked again on every sweep: a sign-in
        lapses without its binary changing."""
        for manifest in self._registry.list_all():
            runtime = getattr(manifest, "runtime", None)
            if getattr(runtime, "transport", "") != "acp-sdk":
                continue
            try:
                binary = self.resolve_binary(manifest)
            except Exception:  # noqa: BLE001 — the per-agent check reports it
                continue
            if binary is not None:
                self._handshake_future(
                    manifest, binary,
                    ask_again=self._session_check_cred(manifest) is not None)

    def _handshake_future(self, manifest: AgentManifest, binary: str, *,
                          ask_again: bool = False):
        """The (single-flight) handshake for this binary identity, already
        resolved when the verdict is cached (unless ``ask_again``)."""
        import concurrent.futures

        identity = self._binary_identity(manifest.slug, binary)
        with self._handshake_lock:
            cached = self._handshakes.get(identity)
            running = self._handshake_futures.get(identity)
            if cached is not None and not ask_again and (
                    running is None or self._session_check_cred(manifest) is None):
                done: concurrent.futures.Future = concurrent.futures.Future()
                done.set_result(dict(cached))
                return done
            future = self._handshake_futures.get(identity)
            if future is None:
                if self._handshake_pool is None:
                    self._handshake_pool = concurrent.futures.ThreadPoolExecutor(
                        max_workers=6, thread_name_prefix="acp-handshake")
                future = self._handshake_pool.submit(
                    self._run_handshake, manifest, binary, identity)
                self._handshake_futures[identity] = future
            return future

    def _run_handshake(self, manifest: AgentManifest, binary: str,
                       identity: tuple) -> dict:
        from agent_os.agents.handshake import acp_handshake

        try:
            return self._run_handshake_inner(manifest, binary, identity, acp_handshake)
        finally:
            with self._handshake_lock:
                self._handshake_futures.pop(identity, None)

    def _run_handshake_inner(self, manifest: AgentManifest, binary: str,
                             identity: tuple, acp_handshake) -> dict:
        env = None
        try:
            # The spawn's own env (credentials, locate-card PATH), so the
            # verdict is about the process a dispatch would start.
            env = self.get_adapter_config(manifest.slug, "").get("env")
        except ValueError:
            pass
        from agent_os.agents import handshake as _handshake
        cred = self._session_check_cred(manifest)
        ask = cred is not None and (
            not cred.session_check_host or _handshake.host_reachable(cred.session_check_host))
        result = acp_handshake([binary] + list(manifest.runtime.args or []),
                               env=env, cwd=self._data_dir if os.path.isdir(
                                   self._data_dir) else None,
                               **({"session_check": cred.session_check} if ask else {}))
        signed_in = result.pop("signed_in", None)
        words = result.pop("signed_in_detail", None)
        if cred is not None:
            with self._handshake_lock:
                known = self._handshakes.get(identity)
            if known is not None and known.get("state") == "ok" and result["state"] != "ok":
                # This binary has answered before and was only asked again for
                # its sign-in: one bad start is not "can't connect".
                result = dict(known)
            if signed_in is not None:
                self._sign_in_answers[manifest.slug] = (identity, signed_in, words)
                if signed_in is False:
                    logger.info("%s: the agent says it is signed out (%s)",
                                manifest.slug, words)
        if result["state"] == "failed":
            logger.warning("ACP handshake failed for %s (%s): %s",
                           manifest.slug, binary, result.get("detail"))
        if result["state"] != "unknown":
            # A timeout is retried on the next sweep; a verdict is kept
            # until the binary changes.
            with self._handshake_lock:
                self._handshakes[identity] = dict(result)
        if result["state"] != "unknown" or signed_in is not None:
            # A sweep may already have reported this agent pending ("unknown",
            # which reads ready) while the handshake ran. Nothing expires by
            # age any more (spec 200), so the verdict is written into the
            # cached entry now and announced, with no re-probe. (A sweep still
            # in flight applies it before it caches: _probe_all.)
            with self._cache_lock:
                cached = self._check_all_cache
                patched = (self._with_landed_handshakes(cached[0])
                           if cached is not None else None)
                if patched is not None and patched is not cached[0]:
                    self._check_all_cache = (patched, cached[1])
                else:
                    patched = None
            if patched is not None:
                self._publish(patched)
        return result

    def _with_landed_handshakes(self, results):
        """``results`` with every pending handshake whose verdict has landed
        since it was read replaced by that verdict, and every sign-in brought
        to the agent's own latest answer (``session_check``); the same list
        when nothing changed. Called under ``_cache_lock`` (spec 136: a
        "failed" verdict must never stay hidden behind "unknown", which reads
        ready)."""
        out = None
        for index, status in enumerate(results):
            answered = self._with_sign_in_answer(status)
            if answered is not status:
                if out is None:
                    out = list(results)
                out[index] = status = answered
            handshake = getattr(status, "handshake", None)
            if not (isinstance(handshake, dict) and handshake.get("pending")):
                continue
            binary = getattr(status, "binary_path", None)
            if not binary:
                continue
            identity = self._binary_identity(status.slug, binary)
            with self._handshake_lock:
                verdict = self._handshakes.get(identity)
            if verdict is None:
                continue
            if out is None:
                out = list(results)
            status = copy.copy(status)
            status.handshake = dict(verdict)
            out[index] = status
        return results if out is None else out

    @staticmethod
    def _session_check_cred(manifest):
        """The credential whose sign-in the agent itself can be asked about
        (``session_check``), or None."""
        if getattr(getattr(manifest, "runtime", None), "transport", "") != "acp-sdk":
            return None
        creds = getattr(getattr(manifest, "setup", None), "credentials", None)
        for cred in creds if isinstance(creds, list) else ():
            if cred.type == "oauth_cli" and cred.required and getattr(cred, "session_check", ""):
                return cred
        return None

    def _sign_in_answer(self, slug: str, binary: str | None) -> tuple[bool | None, str | None]:
        """What this binary last said about its sign-in, and its words."""
        kept = self._sign_in_answers.get(slug)
        if kept is None or not binary or kept[0] != self._binary_identity(slug, binary):
            return None, None
        return kept[1], kept[2]

    def _sign_in_detail(self, slug: str, *, creds_ok: bool) -> str | None:
        if creds_ok:
            return self._auth_failure_details.get(slug)
        kept = self._sign_in_answers.get(slug)
        return kept[2] if kept is not None and kept[1] is False else None

    def _with_sign_in_answer(self, status):
        """``status`` as its agent's latest answer about the sign-in has it,
        or the same object when that changes nothing."""
        slug = getattr(status, "slug", None)
        if slug not in self._sign_in_answers or getattr(status, "installed", None) is not True:
            return status
        manifest = self._registry.get(slug)
        cred = self._session_check_cred(manifest)
        signed_in, _words = self._sign_in_answer(slug, status.binary_path)
        if cred is None or signed_in is None:
            return status
        # The CLI's own status command still has its say.
        refused = signed_in is False or (
            bool(cred.check_command) and self._auth_verdicts.get((slug, cred.key)) is False)
        missing = [k for k in status.missing_credentials if k != cred.key]
        if refused:
            missing.append(cred.key)
        if (cred.key in status.missing_credentials) == refused and (
                status.credential_state is None):
            return status
        if refused:
            self._drop_auth_failure(slug)
            self._refusals.pop(slug, None)
        status = copy.copy(status)
        status.missing_credentials = missing
        status.credentials_configured = not missing
        status.credential_state = None
        status.auth_expired = not missing and slug in self._auth_failures
        status.refusal = self._refusal_for(slug, True, not missing)
        status.sign_in_detail = self._sign_in_detail(slug, creds_ok=not missing)
        status.setup_actions = self._build_actions(
            manifest, True, status.missing_dependencies, missing,
            update_needed=status.update_needed)
        return status

    def _binary_identity(self, slug: str, binary: str) -> tuple:
        try:
            st = os.stat(binary)
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            stamp = (None, None)
        source = self._resolved_sources.get(slug) or {}
        manifest = self._registry.get(slug)
        args = tuple(getattr(getattr(manifest, "runtime", None), "args", None) or ())
        # A desktop launcher script never changes when the app updates in
        # place; the app's own version does. The slug and launch args are
        # part of it: one binary driven two ways is two verdicts.
        return (binary, *stamp, source.get("app_version"), slug, args)

    def forget_handshakes(self) -> None:
        """Drop every cached handshake verdict so the next sweep asks again —
        the user's Refresh, which promises current state."""
        with self._handshake_lock:
            self._handshakes.clear()

    @classmethod
    def _below_floor(cls, installed: bool, version: str | None,
                     min_version: str | None) -> bool:
        """Spec 116 D1: installed, version readable, floor declared, and the
        parsed version is older than the floor. Any missing piece → False."""
        if not installed or not version or not min_version:
            return False
        detected = cls._extract_version(version)
        if not detected:
            return False
        return not cls._version_gte(detected, min_version)

    def cached_status(self, slug: str) -> AgentSetupStatus | None:
        """The slug's entry in the last ``check_all`` sweep, stale or not —
        never probes. For callers who want what the UI last showed (the
        dispatch gates, the login job's diagnostics) without paying for a
        subprocess on the event loop."""
        cached = self._check_all_cache
        if cached is None:
            return None
        for status in cached[0]:
            if status.slug == slug:
                return status
        return None

    def settled_statuses(self) -> list[AgentSetupStatus]:
        """The statuses once a background sweep in progress has finished
        (never call it on the event loop: it waits)."""
        thread = self._refresh_thread
        if thread is not None:
            thread.join()
        return self.check_all()

    def hold_status(self, slug: str) -> None:
        """``slug`` is being updated: until ``release_status`` every check of
        it answers with its last status and starts no process."""
        status = self.cached_status(slug)
        if status is not None:
            self._held_statuses[slug] = status

    def release_status(self, slug: str) -> None:
        self._held_statuses.pop(slug, None)

    def status_held(self, slug: str) -> bool:
        return slug in self._held_statuses

    def check_all_cached(self) -> list[AgentSetupStatus] | None:
        """The last ``check_all`` sweep's statuses, however old — never
        probes, never waits. A missing (never filled, or invalidated) result
        starts one background sweep; None until a sweep has finished. For
        routes that must answer at once (``GET /settings`` is also the
        desktop shell's boot health check)."""
        cached = self._check_all_cache
        if cached is None:
            self._refresh_in_background()
        return None if cached is None else cached[0]

    def last_auth_probe(self, slug: str) -> dict | None:
        """Structured outcome of the last auth probe for ``slug`` (spec 113):
        ``{exit_code, error_class, stderr_category, duration_ms}``, or None
        when no probe has run yet."""
        probe = self._last_auth_probe.get(slug)
        return dict(probe) if probe is not None else None

    def check_all(self, allow_stale: bool = False, *,
                  handshake_wait: float = 0.0,
                  refresh_if_stale: bool = True,
                  cause: str | None = None) -> list[AgentSetupStatus]:
        """Status check for all registered agents.

        Spec 200: a filled cache is served by every call, however old — no
        reader starts a sweep because of age (the composer, Workbench, the
        pin menu and turn starts all read it; opening a menu never starts a
        scan). Only a cache that was never filled, or was invalidated
        (``invalidate_cache()``, after an install or login), probes before
        returning.

        ``cause`` is an event asking for a sweep (the Settings agents page
        opening: "settings"; Refresh: "refresh"). With a cached result it is
        returned at once and one background sweep runs (its changes arrive
        as ``sub_agents.updated``); without one this call's own probe is that
        sweep. It names the sweep in the log.

        ``allow_stale`` and ``refresh_if_stale`` are accepted for the callers
        that pass them; since spec 200 nothing is stale, so neither changes
        anything.
        """
        cached = self._check_all_cache
        if cached is not None:
            if cause is not None:
                self._refresh_in_background(cause=cause, force=True)
            return cached[0]
        return self._probe_all(handshake_wait=handshake_wait, cause=cause)

    def _probe_all(self, *, handshake_wait: float = 0.0, cause: str | None = None,
                   force: bool = False) -> list[AgentSetupStatus]:
        """Run the sweep once, however many callers ask at the same time.

        ``force``: sweep even when a result is cached (an event asked)."""
        with self._probe_lock:
            # Another caller may have finished a sweep while we waited.
            cached = self._check_all_cache
            if cached is not None and not force:
                return cached[0]
            if cause is None:
                cause = self._pending_cause or ("invalidated" if self._ever_swept
                                                else "start")
            self._pending_cause = None
            self._ever_swept = True
            self._sweep_serial += 1
            generation = self._cache_generation
            started = time.monotonic()
            self._sweep_local.in_sweep = True
            try:
                self._start_handshakes()
            finally:
                self._sweep_local.in_sweep = False
            # Unlisted agents (spec 171 B2) are never swept, so no list built
            # from this result shows them; check_agent(slug) still answers.
            slugs = [m.slug for m in self._registry.list_all()
                     if getattr(m, "listed", True) is not False]
            memo = _SweepMemo()
            timings: dict[str, float] = {}

            def _one(slug: str) -> AgentSetupStatus:
                # The sweep's handshake budget and memo reach check_agent
                # through a thread-local, so the per-agent call keeps its
                # plain signature (test seams stub it with one argument).
                local = self._sweep_local
                local.handshake_wait = handshake_wait
                local.in_sweep = True
                local.dep_memo = memo
                t0 = time.monotonic()
                try:
                    status = self.check_agent(slug)
                    self._record_file_mark(slug)
                    return status
                finally:
                    timings[slug] = time.monotonic() - t0
                    local.handshake_wait = None
                    local.in_sweep = False
                    local.dep_memo = None

            pool = self._sweep_executor()
            # Results in registry order, whatever order the agents finish in.
            results = [f.result() for f in [pool.submit(_one, s) for s in slugs]]
            if timings:
                slowest = max(timings, key=timings.get)
                logger.info("check_all sweep (%s): %d agents in %.2fs (slowest: %s %.2fs)",
                            cause, len(results), time.monotonic() - started,
                            slowest, timings[slowest])
            written = False
            with self._cache_lock:
                if generation == self._cache_generation:
                    # A handshake verdict that landed after its agent was read
                    # found no cache entry to patch yet (this sweep was not
                    # cached), so it is applied here, under the lock its
                    # patch also takes (spec 136: a failed handshake must
                    # not read "unknown", i.e. ready).
                    results = self._with_landed_handshakes(results)
                    self._check_all_cache = (results, time.monotonic())
                    written = True
            if written:
                self._publish(results)
            return results

    def check_on_focus(self) -> bool:
        """The app window came back from being away (1202). Starts one
        background sweep (cause "focus"; its changes arrive as
        ``sub_agents.updated``) and returns True, unless a sweep of any cause
        finished or a focus check was started less than
        ``FOCUS_RECHECK_MIN_INTERVAL_SECONDS`` ago. Returns at once either
        way and never probes on the caller's thread."""
        now = time.monotonic()
        with self._cache_lock:
            cached = self._check_all_cache
            recent = [t for t in (self._last_focus_check,
                                  cached[1] if cached is not None else None)
                      if t is not None]
            if recent and now - max(recent) < FOCUS_RECHECK_MIN_INTERVAL_SECONDS:
                return False
            self._last_focus_check = now
        self._refresh_in_background(cause="focus", force=True)
        return True

    def _sweep_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._sweep_pool is None:
            self._sweep_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=SWEEP_MAX_WORKERS, thread_name_prefix="check-all")
        return self._sweep_pool

    def refresh_agent(self, slug: str, *, cause: str = "change") -> AgentSetupStatus:
        """Re-probe one agent and patch it into the cached sweep (spec 136 A.5).

        For the single-agent changes — a login, logout, saved credential,
        located binary, finished install — so the next read costs this
        agent's probe instead of every agent's. Spec 200 adds two causes: the
        agent's file appeared or changed ("file", ``notice_file_changes``) and
        a dispatch the cached status would refuse ("dispatch"). Under the
        probe lock, so a sweep in flight finishes first (its answer for this
        agent may predate the change); not written when the cache was dropped
        meanwhile. Waits for an ACP handshake verdict, like any single-agent
        check. Logs one line naming ``cause``.
        """
        with self._single_recheck_lock():
            generation = self._cache_generation
            started = time.monotonic()
            if cause == "change":
                # A login, a new key, another binary: the last answer about
                # the sign-in predates it. (A re-check keeps it: a timeout
                # then leaves the status as it was.)
                self._sign_in_answers.pop(slug, None)
            status = self.check_agent(slug)
            self._record_file_mark(slug)
            logger.info("agent re-check (%s): %s in %.2fs", cause, slug,
                        time.monotonic() - started)
            results = None
            with self._cache_lock:
                cached = self._check_all_cache
                if cached is not None and generation == self._cache_generation:
                    results = [status if getattr(r, "slug", None) == slug else r
                               for r in cached[0]]
                    self._check_all_cache = (results, cached[1])
            if results is not None:
                self._publish(results)
            return status

    @contextlib.contextmanager
    def _single_recheck_lock(self):
        """The probe lock, marked as held by a single-agent re-check."""
        with self._probe_lock:
            self._single_recheck = True
            try:
                yield
            finally:
                self._single_recheck = False

    # ------------------------------------------------------------------
    # Spec 200 §5.4: an agent's file appeared or changed (turn start)
    # ------------------------------------------------------------------

    def _file_mark(self, slug: str) -> tuple | None:
        """What the files that decide ``slug``'s status look like now, read
        with file operations only — ``stat``, ``shutil.which``, globs, a
        desktop app's Info.plist (no Spotlight query), the agent's own
        credential file. Never a process. None for an agent with nothing to
        look at (built-in, or not a manifest this engine can read).

        Covers the binary the cached status was built on (the user-chosen
        location, the pinned path), the places a not-installed agent would
        appear (PATH, ``auto_detect``, the desktop app locations), and the
        sign-in state a manifest names as a file (``agent_store``: dsh's
        credentials). Sign-in states only a CLI launch can read (every
        ``oauth_cli`` probe) are not covered.
        """
        manifest = self._registry.get(slug)
        if not isinstance(manifest, AgentManifest) or manifest.runtime.adapter == "built_in":
            return None
        current_os = detect_os()

        def stamp(path):
            if not path:
                return None
            try:
                real = os.path.realpath(path)
                st = os.stat(real)
            except OSError:
                return (path, None)
            return (path, real, st.st_mtime_ns, st.st_size)

        parts: list = []
        override = self._override_for(slug)
        if override:
            parts.append(("override", stamp(override.get("binary"))))
        parts.append(("pinned", stamp(self._resolved_paths.get(slug))))
        command = manifest.runtime.command
        if command:
            parts.append(("path", stamp(shutil.which(command))))
        for raw_path in manifest.setup.auto_detect.get(current_os, []):
            for candidate in _expand_auto_detect_entry(self._expand_auto_detect_raw(raw_path)):
                if os.path.isfile(candidate):
                    parts.append(("auto_detect", stamp(candidate)))
        if manifest.setup.desktop_apps:
            from agent_os.agents.desktop_apps import find_desktop_app
            for app in manifest.setup.desktop_apps:
                # ``mdfind`` is a process: only the fixed install locations.
                hit = find_desktop_app(app, current_os, mdfind=lambda _bundle_id: [])
                parts.append(("desktop_app", app.label, None if hit is None
                              else (stamp(hit.executable), hit.version)))
        for cred in manifest.setup.credentials:
            if cred.agent_store:
                parts.append(("agent_store", cred.key,
                              stamp(agent_store_path(cred.agent_store)),
                              stamp(agent_store_env_file(cred.agent_store))))
        return tuple(parts)

    def _record_file_mark(self, slug: str) -> None:
        """Remember ``slug``'s files as they are now: its status was just
        probed, so this is what the cached status was built on."""
        try:
            mark = self._file_mark(slug)
        except Exception:  # noqa: BLE001 — a bad mark only skips the lookup
            logger.debug("file mark failed for %s", slug, exc_info=True)
            mark = None
        if mark is None:
            self._file_marks.pop(slug, None)
        else:
            self._file_marks[slug] = mark

    def changed_agent_files(self) -> list[str]:
        """The agents in the cached sweep whose files differ from the ones
        their status was probed with. File operations only; [] without a
        cached sweep (the next sweep looks at everything anyway)."""
        cached = self._check_all_cache
        if cached is None:
            return []
        changed: list[str] = []
        for status in cached[0]:
            slug = getattr(status, "slug", None)
            recorded = self._file_marks.get(slug) if isinstance(slug, str) else None
            if recorded is None:
                continue
            try:
                now = self._file_mark(slug)
            except Exception:  # noqa: BLE001 — never re-check on a lookup error
                logger.debug("file lookup failed for %s", slug, exc_info=True)
                continue
            if now != recorded:
                changed.append(slug)
        return changed

    def notice_file_changes(self) -> None:
        """At turn start: look, on a thread of its own, for agents whose file
        appeared or changed since their status was probed, and re-check only
        those (``refresh_agent``, cause "file"). Returns at once — a turn
        never waits on it (spec 101). One lookup at a time; none while a
        sweep runs (it reads every agent afresh) or before the first one."""
        if self._check_all_cache is None or self._probe_lock.locked():
            return
        thread = self._file_lookup_thread
        if thread is not None and thread.is_alive():
            return

        def _run() -> None:
            try:
                for slug in self.changed_agent_files():
                    # Found again from scratch: a new copy may now win.
                    self.invalidate_resolved_path(slug)
                    self.refresh_agent(slug, cause="file")
            except Exception:
                logger.warning("agent file lookup failed", exc_info=True)

        thread = threading.Thread(target=_run, name="agent-file-lookup", daemon=True)
        self._file_lookup_thread = thread
        thread.start()

    def set_status_listener(self, listener) -> None:
        """``listener(results)`` is called, from the sweeping thread, when a
        cached result differs from the previous one. The first sweep is the
        baseline: nothing was shown before it."""
        self._status_listener = listener

    def _publish(self, results) -> None:
        try:
            digest = _status_digest(results)
        except Exception:  # noqa: BLE001 — never fail a sweep over its digest
            logger.warning("sweep digest failed", exc_info=True)
            return
        previous, self._published_digest = self._published_digest, digest
        if previous is None or previous == digest or self._status_listener is None:
            return
        try:
            self._status_listener(results)
        except Exception:  # noqa: BLE001 — a dead WS must not fail the sweep
            logger.warning("sub-agent status listener failed", exc_info=True)

    def warm(self) -> None:
        """Start the first sweep in the background (daemon start), so the
        first Settings open finds a result instead of running the sweep."""
        self._refresh_in_background(cause="start")

    def _refresh_in_background(self, cause: str | None = None,
                               force: bool = False) -> None:
        """Start one daemon-thread sweep unless one is already running.
        ``force`` sweeps even over a cached result (an event asked).

        A sweep in flight answers the ask, so nothing starts. A single-agent
        re-check holding the lock does not (it reads one agent): an event's
        sweep (``force``) then starts and waits its turn behind it."""
        if self._probe_lock.locked() and not (force and self._single_recheck):
            return
        thread = self._refresh_thread
        if thread is not None and thread.is_alive():
            return

        def _run() -> None:
            try:
                self._probe_all(cause=cause, force=force)
            except Exception:
                logger.warning("background check_all refresh failed", exc_info=True)

        thread = threading.Thread(target=_run, name="check-all-refresh", daemon=True)
        self._refresh_thread = thread
        thread.start()

    def invalidate_cache(self, cause: str | None = None) -> None:
        """Drop the cached ``check_all()`` result.

        Call this after any orbital-driven action that could change
        agent install/auth status (install, login, logout, etc.) so that
        the next ``check_all()`` re-probes the system. This also drops the
        copy ``allow_stale`` would serve, and keeps a sweep already in flight
        from writing its (possibly pre-install) result back.

        ``cause`` names the sweep this leads to in the log ("install"); the
        default is "invalidated".
        """
        with self._cache_lock:
            self._cache_generation += 1
            self._check_all_cache = None
            if cause is not None:
                self._pending_cause = cause

    def invalidate_resolved_path(self, slug: str) -> None:
        """Forget the cached binary path for one agent.

        ``resolve_binary`` caches for the daemon's whole lifetime and nothing
        else ever drops an entry, so an agent that gains (or loses) a binary
        mid-run keeps reporting the stale answer — the same shape as the
        claude-code stale-binary-path issue. Call this after any action that
        changes what is on disk for ``slug``.
        """
        self._resolved_paths.pop(slug, None)
        self._resolved_sources.pop(slug, None)
        self._resolved_misses.pop(slug, None)
        self._override_hits.discard(slug)
        self._override_missing.pop(slug, None)

    # ------------------------------------------------------------------
    # The locate card: user-chosen location
    # ------------------------------------------------------------------

    def _override_for(self, slug: str) -> dict | None:
        store = self._sub_agent_config_store
        get = getattr(store, "get_override", None) if store is not None else None
        if not callable(get):
            return None
        try:
            return get(slug)
        except Exception:  # noqa: BLE001 — a broken store must not hide the agent
            logger.warning("Failed to read the location override for %s", slug, exc_info=True)
            return None

    @staticmethod
    def _prepend_path(path_prepend: list[str], base: str | None = None) -> str:
        """``path_prepend`` in front of ``base`` (the daemon PATH by default),
        each directory once."""
        existing = [p for p in (base if base is not None
                                else os.environ.get("PATH", "")).split(os.pathsep) if p]
        front = [p for p in path_prepend if p]
        return os.pathsep.join(front + [p for p in existing if p not in front])

    def _override_env(self, override: dict | None) -> dict[str, str] | None:
        """The daemon env with the override's PATH entries in front, for the
        version check and the Test button. None when there is nothing to add."""
        if not override or not override.get("path_prepend"):
            return None
        env = dict(os.environ)
        env["PATH"] = self._prepend_path(list(override["path_prepend"]))
        return env

    def test_override(self, slug: str, binary: str,
                      path_prepend: list[str] | None = None) -> dict:
        """Run the manifest's ``check_command`` against ``binary`` with
        ``path_prepend`` in front of PATH — the locate card's Test. No shell:
        the binary is argv[0] (a path with spaces survives), the rest of the
        check command is split like a shell would.

        Returns ``{"ok", "version_output"}`` or ``{"ok": False, "error"}``
        with the CLI's own words."""
        manifest = self._registry.get(slug)
        if manifest is None:
            return {"ok": False, "error": f"Unknown agent: {slug}"}
        if not os.path.isfile(binary):
            return {"ok": False, "error": f"No file at {binary}."}
        result = self._test_override_version(manifest, binary, path_prepend)
        if not result.get("ok") or getattr(manifest.runtime, "transport", "") != "acp-sdk":
            return result
        # An ACP agent must also answer the handshake: a binary that prints a
        # version but takes another launch contract (dsh 0.1 vs 0.2) would
        # otherwise be saved and fail every dispatch.
        from agent_os.agents.handshake import acp_handshake
        env = {"PATH": self._prepend_path(list(path_prepend or []))}
        handshake = acp_handshake([binary] + list(manifest.runtime.args or []), env=env)
        if handshake["state"] == "failed":
            return {"ok": False, "error": (
                f"{os.path.basename(binary)} started but did not answer Orbital's "
                f"handshake: {handshake.get('detail') or 'no details'}")}
        return result

    def _test_override_version(self, manifest: AgentManifest, binary: str,
                               path_prepend: list[str] | None) -> dict:
        """The version half of the locate card's Test."""
        check = manifest.setup.check_command or ""
        if not check:
            # Spec 127 D2: an agent with no check command (dsh is an ACP
            # stdio server that takes only ``--config``) cannot be asked
            # for a version — running it bare would block on stdin until
            # the timeout. Existence plus executability is the whole test;
            # the card says so with an empty ``version_output``.
            if not os.access(binary, os.X_OK):
                return {"ok": False, "error": f"{binary} is not executable."}
            return {"ok": True, "version_output": ""}
        command = manifest.runtime.command or ""
        rest = ""
        if check and command and (check == command or check.startswith(command + " ")):
            rest = check[len(command):]
        elif check:
            # A check command that does not start with the agent's own
            # command (unusual) — run the binary with no arguments.
            rest = ""
        try:
            argv = [binary] + shlex.split(rest)
        except ValueError as exc:
            return {"ok": False, "error": f"Bad check command: {exc}"}
        env = dict(os.environ)
        env["PATH"] = self._prepend_path(list(path_prepend or []))
        try:
            result = subprocess.run(
                argv, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=15, env=env,
                creationflags=win_no_window_flags(),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"{os.path.basename(binary)} did not answer within 15 s."}
        except PermissionError:
            return {"ok": False, "error": f"{binary} is not executable."}
        except (FileNotFoundError, OSError) as exc:
            return {"ok": False, "error": f"Could not run {binary}: {exc}"}
        out = (result.stdout or "").strip()
        err = (result.stderr or "").strip()
        if result.returncode != 0:
            tail = (err or out).splitlines()[-3:]
            return {"ok": False, "error": " ".join(tail) or
                    f"{os.path.basename(binary)} exited with code {result.returncode}."}
        if not out and not err:
            return {"ok": False, "error": f"{os.path.basename(binary)} printed nothing."}
        return {"ok": True, "version_output": out or err}

    def resolve_binary(self, manifest: AgentManifest) -> str | None:
        """Find the agent binary.

        Strategy:
        0. The user-chosen location (the locate card). Its file gone → the
           rest of the strategies, because vendor updates move their CLI (the
           Codex desktop app keeps it under ``bin/<hash>/``); only when they
           find nothing either is it reported as ``override_missing``.
        1. A vendor desktop app declared ``order: before_cli`` (the vendor's
           primary distribution — DSH Desktop).
        2. shutil.which(command) — works if PATH is correct
        3. Expand and probe auto_detect paths for current OS
        4. A desktop app declared ``order: after_cli`` (a standalone CLI the
           user installed wins over the copy inside the app). With
           ``setup.binary_choice: newest``, 2-4 are all looked at and the
           copy reporting the highest version wins (Codex: ChatGPT.app's
           copy runs ahead of Homebrew's); ties keep this order.
        5. Try check_command via subprocess

        A candidate counts only if it also starts (spec 144, ``_starts``):
        one that is there but fails its version check is passed over for the
        next, in this same order.

        Returns absolute path or None. The answer is pinned until its file
        disappears — an app update that moves its CLI, a self-updating CLI
        that relocates (the claude-code stale-path bug) — and then resolved
        afresh instead of being reported "installed" until a restart.
        """
        slug = manifest.slug
        cached = self._resolved_paths.get(slug)
        if cached is not None:
            # Only a pin this resolver made (it always records a source) is
            # re-checked; a path seeded into the cache directly is the
            # caller's assertion and is taken as given.
            if slug not in self._resolved_sources or os.path.isfile(cached):
                return cached
            logger.info("resolved binary for %s is gone (%s) — resolving again",
                        slug, cached)
            self.invalidate_resolved_path(slug)

        # Spec 136 B.4: inside a sweep, that same sweep's "not found" stands.
        in_sweep = getattr(self._sweep_local, "in_sweep", False)
        if in_sweep and self._resolved_misses.get(slug) == self._sweep_serial:
            return None
        found = self._resolve_uncached(manifest)
        if found is None:
            if in_sweep:
                self._resolved_misses[slug] = self._sweep_serial
        else:
            self._resolved_misses.pop(slug, None)
        return found

    def _resolve_uncached(self, manifest: AgentManifest) -> str | None:
        """``resolve_binary``'s strategies 0-5, without the caches."""
        slug = manifest.slug

        # Strategy 0: the user chose the location.
        override = self._override_for(slug)
        if override is not None:
            chosen = override["binary"]
            exists = os.path.isfile(chosen)
            if exists and self._accept(manifest, chosen, {"kind": "override"},
                                       check_env=self._override_env(override)):
                self._override_missing.pop(slug, None)
                self._override_hits.add(slug)
                # D3 rule, same reason as strategy 3: the dependency checks
                # (``node --version``) run on the daemon PATH.
                for directory in override.get("path_prepend") or []:
                    _append_to_daemon_path(directory)
                return chosen
            self._override_hits.discard(slug)
            found = self._detect(manifest)
            # "Gone" only when the file is: one that is there but does not
            # start reads as plain not-found (spec 144).
            if found is None and not exists:
                self._override_missing[slug] = chosen
            else:
                self._override_missing.pop(slug, None)
            return found

        return self._detect(manifest)

    def _detect(self, manifest: AgentManifest) -> str | None:
        """``resolve_binary``'s strategies 1-5: finding the agent unaided."""
        slug = manifest.slug
        current_os = detect_os()

        # Strategy 1: the vendor's desktop app, when it is the primary route.
        hit = self._desktop_app_binary(manifest, current_os, "before_cli")
        if hit is not None:
            return hit

        command = manifest.runtime.command
        if not command:
            return None

        # Strategies 2-4: PATH, auto_detect, an after_cli desktop app. The
        # first copy that starts, or with ``binary_choice: newest`` every
        # copy that starts, the highest version winning (batch 1122: the
        # codex inside ChatGPT.app runs ahead of Homebrew's and lists models
        # the older CLI cannot see).
        newest = manifest.setup.binary_choice == "newest"
        found = []
        for hit in self._unaided_candidates(manifest, current_os, command,
                                            dedupe=newest):
            found.append(hit)
            if not newest:
                break
        if found:
            path, source, extra_dir = (self._newest_of(manifest, found)
                                       if len(found) > 1 else found[0])
            self._pin(slug, path, source)
            if extra_dir:
                # Spec 115 D3 rule: a binary found in auto_detect is one
                # shutil.which could not see, so its directory is not on
                # PATH. An npm entry point is a `#!/usr/bin/env node` shim and
                # the manifest's Node.js dependency is checked with
                # `node --version` on the same PATH — both would fail, and
                # the agent would read "installed" and die at dispatch.
                _append_to_daemon_path(extra_dir)
            return path

        # Strategy 5: try check_command via subprocess
        if manifest.setup.check_command:
            result = self._run_check_command(manifest.setup.check_command)
            if result is not None:
                # check_command succeeded, so the command is available
                # Use shutil.which one more time or fall back to bare command
                path = shutil.which(command)
                if path and self._accept(manifest, path, {"kind": "check_command"}):
                    return path

        return None

    def _unaided_candidates(self, manifest: AgentManifest, current_os: str,
                            command: str, *, dedupe: bool):
        """Strategies 2-4 in order, lazily: ``(path, source, extra_dir)`` for
        each copy that starts. One per auto_detect entry (a glob's newest
        match that starts, spec 144). ``dedupe`` skips a file already yielded
        under another name (npm's shim on PATH and in auto_detect)."""
        seen: set[str] = set()

        def fresh(path: str) -> bool:
            if not dedupe:
                return True
            real = os.path.normcase(os.path.realpath(path))
            if real in seen:
                return False
            seen.add(real)
            return True

        # Strategy 2: shutil.which
        path = shutil.which(command)
        if path and fresh(path) and self._accept(manifest, path, {"kind": "path"}):
            yield path, {"kind": "path"}, None

        # Strategy 3: auto_detect paths for current OS
        for raw_path in manifest.setup.auto_detect.get(current_os, []):
            expanded = self._expand_auto_detect_raw(raw_path)
            for candidate in _expand_auto_detect_entry(expanded):
                if not os.path.isfile(candidate) or not fresh(candidate):
                    continue
                if not self._accept(manifest, candidate, {"kind": "auto_detect"},
                                    extra_dir=os.path.dirname(candidate)):
                    continue
                yield candidate, {"kind": "auto_detect"}, os.path.dirname(candidate)
                break

        # Strategy 4: the CLI inside a desktop app, behind a standalone CLI.
        hit = self._desktop_app_binary(manifest, current_os, "after_cli")
        if hit is not None and fresh(hit):
            yield hit, dict(self._resolved_sources.get(manifest.slug) or {}), None

    def _expand_auto_detect_raw(self, raw_path: str) -> str:
        """One ``auto_detect`` entry with its placeholders expanded."""
        # ${ORBITAL_DATA_DIR} is resolved before expandvars: it is not an
        # environment variable, and dev daemons never export one.
        substituted = raw_path.replace(ORBITAL_DATA_DIR_TOKEN, self._data_dir)
        expanded = os.path.expandvars(os.path.expanduser(substituted))
        if ORBITAL_DATA_DIR_TOKEN in raw_path:
            # Token entries mix separators on Windows (the manifest half
            # is written with forward slashes, the data dir is OS-native).
            # isfile() tolerates that; the spawn command should not.
            # Scoped to token entries only: plain auto_detect paths are
            # returned verbatim, as they always were.
            expanded = os.path.normpath(expanded)
        return expanded

    def _newest_of(self, manifest: AgentManifest, found: list) -> tuple:
        """The copy whose version check reported the highest version. One
        that printed no readable version (a timeout, a dev build) never beats
        one that did; ties keep the earlier copy. Reads the outputs the start
        checks already cached — no extra launch."""
        def rank(item):
            index, (path, source, extra_dir) = item
            self._pin(manifest.slug, path, source)  # the key reads the source
            key = release_key(self._start_output(manifest, path, extra_dir))
            return (key is not None, key or (), -index)

        best = max(enumerate(found), key=rank)[1]
        if best is not found[0]:
            logger.info("%s: %d copies found; using %s over %s (newer version)",
                        manifest.slug, len(found), best[0],
                        ", ".join(f[0] for f in found if f is not best))
        return best

    def _pin(self, slug: str, path: str, source: dict) -> None:
        self._resolved_paths[slug] = path
        self._resolved_sources[slug] = source

    def _desktop_app_binary(self, manifest: AgentManifest, current_os: str,
                            order: str) -> str | None:
        """The CLI inside the first installed desktop app of this ``order``.

        Not appended to the daemon PATH: these launchers are self-contained
        (DSH's runs the app's own Electron as node; ChatGPT's execs a signed
        binary beside it), and putting an app's private bin dir on PATH
        would shadow the user's own tools.
        """
        from agent_os.agents.desktop_apps import find_desktop_app

        for app in manifest.setup.desktop_apps:
            if app.order != order:
                continue
            hit = find_desktop_app(app, current_os)
            if hit is None:
                continue
            if not self._accept(manifest, hit.executable, {
                "kind": "desktop_app", "label": hit.label,
                "app_path": hit.app_path, "app_version": hit.version,
            }):
                continue
            return hit.executable
        return None

    def _find_companion(self, manifest: AgentManifest) -> dict | None:
        """The first installed companion app of ``manifest``, or None."""
        apps = getattr(manifest.setup, "companion_apps", None) or []
        if not apps:
            return None
        from agent_os.agents.desktop_apps import find_companion_app

        current_os = detect_os()
        for app in apps:
            hit = find_companion_app(app, current_os)
            if hit is not None:
                return {"label": hit.label, "app_path": hit.app_path,
                        "app_version": hit.version}
        return None

    def companion_app(self, slug: str) -> dict | None:
        """The companion app the last check of ``slug`` found while its CLI
        was missing, or None (CLI present, no app, or never checked)."""
        hit = self._companion_hits.get(slug)
        return dict(hit) if hit else None

    def resolved_source(self, slug: str) -> dict | None:
        """Where the pinned binary for ``slug`` came from, or None."""
        source = self._resolved_sources.get(slug)
        return dict(source) if source else None

    def check_dependencies(self, manifest: AgentManifest) -> tuple[bool, list[str]]:
        """Run each dependency check_command via subprocess.

        Returns (all_met, missing_names).
        """
        missing: list[str] = []
        # Spec 136 B.2: within one sweep, each distinct check runs once.
        memo = getattr(self._sweep_local, "dep_memo", None)
        for dep in manifest.setup.dependencies:
            if memo is not None:
                ok = memo.get(("dependency", dep.check_command, dep.min_version),
                              lambda dep=dep: self._check_single_dependency(
                                  dep.check_command, dep.min_version))
            else:
                ok = self._check_single_dependency(dep.check_command, dep.min_version)
            if not ok:
                missing.append(dep.name)
        return (len(missing) == 0, missing)

    def check_credentials(self, manifest: AgentManifest, resolved_binary: str | None = None) -> tuple[bool, list[str]]:
        """Check required credentials in credential_store or env vars.

        Returns (all_configured, missing_keys).
        """
        missing, _state = self._evaluate_credentials(manifest, resolved_binary)
        return (len(missing) == 0, missing)

    def _evaluate_credentials(self, manifest: AgentManifest,
                              resolved_binary: str | None, *,
                              probe_cli_auth: bool = True) -> tuple[list[str], str | None]:
        """Missing required credential keys, plus the ``model_provider`` state.

        The state is None unless the manifest declares a ``model_provider``
        credential; only its "missing" answer counts as a missing key.

        ``probe_cli_auth=False`` (the agent is not installed) reports every
        probed ``oauth_cli`` credential missing without spawning its probe.
        """
        missing: list[str] = []
        state: str | None = None
        for cred in manifest.setup.credentials:
            if not cred.required:
                continue
            if cred.type == "model_provider":
                state = self._model_provider_state(manifest, cred, resolved_binary)
                if state == "missing":
                    missing.append(cred.key)
                continue
            # oauth_cli: check via CLI command
            if cred.type == "oauth_cli":
                # The agent's own answer (``session_check``), when it gave one.
                signed_in = (self._sign_in_answer(manifest.slug, resolved_binary)[0]
                             if cred is self._session_check_cred(manifest) else None)
                if not cred.check_command and signed_in is not None:
                    if signed_in is False:
                        missing.append(cred.key)
                    continue
                if not cred.check_command:
                    # The CLI owns the login but offers no status probe
                    # (MiniMax Code). Orbital can neither confirm nor deny
                    # the sign-in, so say so instead of reporting a missing
                    # credential that would read as "not logged in"; the
                    # spawn surfaces the CLI's own auth error if it is.
                    state = state or "unknown"
                    continue
                if not probe_cli_auth:
                    missing.append(cred.key)
                    continue
                verdict = self._cli_auth_verdict(cred, manifest.runtime.command,
                                                 resolved_binary, slug=manifest.slug)
                remembered = (manifest.slug, cred.key)
                if verdict is None:
                    # Spec 136 decision 2: the probe timed out. Keep the last
                    # answer; with none, the sign-in is unknown — never a
                    # Login button for a CLI that simply did not answer.
                    verdict = self._auth_verdicts.get(remembered)
                    if verdict is None and signed_in is None:
                        state = state or "unknown"
                        continue
                else:
                    self._auth_verdicts[remembered] = verdict
                if signed_in is False:
                    # Cursor's status command says yes to a lapsed sign-in;
                    # the agent itself refused, and that is what a dispatch
                    # would meet. Telemetry gets the refusal, not the "yes".
                    self._last_auth_probe[manifest.slug] = {
                        "exit_code": None, "error_class": None,
                        "stderr_category": "not_logged_in", "duration_ms": None}
                if verdict is False or signed_in is False:
                    missing.append(cred.key)
                continue
            # The agent's own store wins over anything Orbital injects
            # (DSH Desktop's credentials file) — a key there is configured,
            # and so is anything else in it the agent can run on (another
            # provider's key, its account sign-in, its own dotenv file).
            if cred.agent_store and agent_store_satisfies(
                    cred.agent_store, cred.env_var or cred.key):
                continue
            # Check credential store
            if self._credential_store is not None:
                value = self._credential_store.get(cred.key)
                if value:
                    continue
            # Check environment variable
            env_key = cred.env_var or cred.key
            if os.environ.get(env_key):
                continue
            missing.append(cred.key)
        return missing, state

    def _model_provider_state(self, manifest: AgentManifest, cred,
                              resolved_binary: str | None) -> str:
        """Readiness of a credential that follows the configured model's provider.

        "configured": a credential card holds the key Orbital would inject for
        that provider, or the CLI's own auth probe answers ready. "missing":
        the probe says the provider has no credentials. "unknown": no model is
        configured (the CLI picks its own default), the binary is absent, or
        the probe gave no verdict — dispatchable, but only the CLI can tell.
        Which credential the CLI finally uses is its own resolution order;
        this never claims one.
        """
        model = self._configured_model(manifest.slug)
        if not model or resolved_binary is None:
            return "unknown"
        if self._card_key_for_model(cred, model)[1]:
            return "configured"
        verdict = self._probe_model_auth(
            cred, manifest.runtime.command, resolved_binary, model)
        if verdict is None:
            return "unknown"
        return "configured" if verdict else "missing"

    def _configured_model(self, slug: str) -> str | None:
        from agent_os.daemon_v2.sub_agent_config_store import resolve_params
        return resolve_params(slug, self._sub_agent_config_store).get("model") or None

    def _card_key_for_model(self, cred, model: str) -> tuple[str, str]:
        """(env_var, key) from the user's cards for ``model``'s provider, or ("", "").

        Exactly one entry can match — the one naming the model's provider — so
        at most one card key is ever looked up, let alone injected.
        """
        if self._card_store is None or "/" not in model:
            return "", ""
        provider = model.split("/", 1)[0]
        for entry in cred.provider_keys:
            if entry.get("provider") != provider or not entry.get("env_var"):
                continue
            try:
                key = self._card_store.key_for_provider(
                    entry.get("card_provider") or provider, entry.get("card_region"))
            except Exception:
                logger.warning("credential-card lookup failed for provider %s",
                               provider, exc_info=True)
                return "", ""
            return (entry["env_var"], key) if key else ("", "")
        return "", ""

    def _probe_model_auth(self, cred, command: str | None, resolved_binary: str,
                          model: str) -> bool | None:
        """Run the CLI's auth probe for ``model``: True ready, False missing, None unknown.

        Built as an argv list — the model is user text and never meets a shell.
        """
        import json as _json
        import shlex
        try:
            argv = shlex.split(cred.check_command)
        except ValueError:
            return None
        if not argv:
            return None
        if command and argv[0] == command:
            argv[0] = resolved_binary
        argv = [model if token == "{model}" else token for token in argv]
        try:
            result = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                creationflags=win_no_window_flags(),
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        lines = (result.stdout or "").strip().splitlines()
        try:
            data = _json.loads(lines[-1]) if lines else None
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        actual = str(_json_field(data, cred.check_field))
        if actual == cred.check_value:
            return True
        if cred.check_missing_value and actual == cred.check_missing_value:
            return False
        return None

    def _check_cli_auth(self, cred, command: str | None = None,
                        resolved_binary: str | None = None, *,
                        slug: str | None = None) -> bool:
        """Whether the CLI says it is signed in; a timeout reads as False."""
        return self._cli_auth_verdict(cred, command, resolved_binary, slug=slug) is True

    def _cli_auth_verdict(self, cred, command: str | None = None,
                          resolved_binary: str | None = None, *,
                          slug: str | None = None,
                          env: dict | None = None,
                          capture: dict | None = None) -> bool | None:
        """Run a CLI command to check auth status (e.g. claude auth status --json).

        None when the probe timed out: no answer, not a "signed out" one.

        Parses JSON output and checks check_field == check_value.

        Spec 116 D7: every False used to be silent — a CLI too old to know
        ``auth status`` (exit 1), a probe past the 10 s timeout, or garbage
        output all read as "not logged in" with nothing in the log. Each
        False now writes ONE warning naming the slug, the binary, and the
        exit code or exception class plus the first 200 chars of stderr; the
        structured outcome is kept for the dispatch gate's telemetry.
        """
        import json as _json
        if not cred.check_command:
            return False
        check_cmd = self._substitute_binary(cred.check_command, command, resolved_binary)
        key = slug or cred.key
        started = time.monotonic()

        def _record(ok: bool, *, exit_code: int | None, exc: BaseException | None,
                    stderr: str, why: str) -> bool:
            duration_ms = int((time.monotonic() - started) * 1000)
            self._last_auth_probe[key] = {
                "exit_code": exit_code,
                "error_class": error_class_of(exc),
                "stderr_category": classify_stderr(stderr or why),
                "duration_ms": duration_ms,
            }
            if not ok:
                # ``check_cmd`` is the probe only: the resolved binary plus
                # the manifest's status args (never a login/update command).
                logger.warning(
                    "auth probe failed for %s (%s): `%s` -> %s; stderr: %r",
                    key, cred.key, check_cmd, why, (stderr or "")[:200],
                )
            return ok

        if env is None and slug and "@" not in slug:
            # Spec 212 §7.3: the normal login's status runs with the spawn's
            # env (``launch_env(slug, "home")``), so a locate card's
            # CLAUDE_CONFIG_DIR / CODEX_HOME is the home it reads.
            env = self._home_probe_env(slug)
        try:
            result = subprocess.run(
                check_cmd,
                shell=True,
                capture_output=True,
                text=True,
                # CLIs emit UTF-8; the Windows ANSI default crashes the
                # decode on non-ASCII output (see test_subprocess_encoding).
                encoding="utf-8",
                errors="replace",
                timeout=10,
                creationflags=win_no_window_flags(),
                **({"env": env} if env is not None else {}),
            )
            # Tests hand back MagicMock results: only a real string is text.
            stderr = result.stderr if isinstance(result.stderr, str) else ""
            stdout = result.stdout if isinstance(result.stdout, str) else ""
            if capture is not None:
                capture["stdout"] = stdout
            elif slug and "@" not in slug and self.account_spec(slug) is not None:
                self._home_status_stdout[slug] = stdout
            if result.returncode != 0:
                return _record(False, exit_code=result.returncode, exc=None,
                               stderr=stderr or stdout,
                               why=f"exit code {result.returncode}")
            if not cred.check_field:
                # Exit-code mode: a CLI whose status command prints plain
                # text (`codex login status`) and signals via its exit code.
                # Shell-neutral, unlike wrapping it in `&& echo '{...}'`,
                # which cmd.exe cannot run.
                return _record(True, exit_code=0, exc=None, stderr="", why="")
            try:
                data = _json.loads(result.stdout)
            except (_json.JSONDecodeError, ValueError) as exc:
                return _record(False, exit_code=0, exc=exc, stderr=stderr or stdout,
                               why=f"{type(exc).__name__} parsing stdout")
            actual = str(_json_field(data, cred.check_field))
            ok = actual.lower() == cred.check_value.lower()
            return _record(ok, exit_code=0, exc=None,
                           stderr=stderr or f"{cred.check_field}={actual}",
                           why=f"{cred.check_field}={actual!r}, expected {cred.check_value!r}")
        except subprocess.TimeoutExpired as exc:
            _record(False, exit_code=None, exc=exc, stderr="",
                    why="TimeoutExpired after 10s")
            return None
        except (FileNotFoundError, OSError, ValueError) as exc:
            return _record(False, exit_code=None, exc=exc, stderr=str(exc),
                           why=f"{type(exc).__name__}: {exc}")

    def _home_probe_env(self, slug: str) -> dict | None:
        """``launch_env(slug, "home")`` for an agent with an accounts
        section; None (inherit, as before) for every other agent, or when
        the env cannot be built."""
        if self.account_spec(slug) is None:
            return None
        try:
            return self.launch_env(slug, "home")
        except Exception:  # noqa: BLE001 — fall back to the inherited env
            logger.warning("accounts: could not build %s's env", slug, exc_info=True)
            return None

    @staticmethod
    def _substitute_binary(cmd: str, command: str | None, resolved: str | None) -> str:
        """Replace a bare command name with the resolved absolute path.

        E.g. 'claude auth status --json' → '/Users/x/.claude/local/claude auth status --json'
        Only substitutes if the command appears at the start of the string.
        """
        if not resolved or not command:
            return cmd
        if cmd == command or cmd.startswith(command + " "):
            # The command runs through a shell: a launcher inside an app
            # bundle ("/Applications/DeepSeek Harness.app/…", Claude's
            # "Application Support") would split at its first space.
            quoted = f'"{resolved}"' if " " in resolved else resolved
            return quoted + cmd[len(command):]
        return cmd

    def get_resolved_path(self, slug: str) -> str | None:
        """Return cached resolved binary path. Call check_agent first."""
        return self._resolved_paths.get(slug)

    def get_adapter_config(
        self,
        slug: str,
        project_workspace: str,
        credential_overrides: dict | None = None,
    ) -> dict:
        """Build adapter-config-compatible dict from manifest + resolved path.

        This is the bridge between manifest world and existing CLIAdapter world.

        Raises ValueError if agent not found or not installed.
        """
        manifest = self._registry.get(slug)
        if manifest is None:
            raise ValueError(f"Unknown agent: {slug}")

        # Through resolve_binary, never the raw cache: a pinned path whose
        # file has gone must re-resolve, not spawn into ENOENT.
        binary = self.resolve_binary(manifest)
        if binary is None:
            raise ValueError(f"Agent '{slug}' not installed or binary not found")

        env = self._spawn_env(manifest, credential_overrides)

        # Merge daemon-level sub-agent config (model/effort/etc.) into argv.
        # Persisted overrides win when no manifest arg conflicts; we simply
        # append, leaving the CLI to take the last-wins value if duplicated.
        extra_args: list[str] = []
        if self._sub_agent_config_store is not None:
            try:
                extra_args = list(
                    self._sub_agent_config_store.build_extra_args(slug)
                )
            except Exception:
                logger.warning(
                    "Failed to build sub-agent extra args for %s",
                    slug, exc_info=True,
                )
        return self._finish_adapter_config(manifest, binary, project_workspace,
                                           env, extra_args)

    def _spawn_env(self, manifest: AgentManifest,
                   credential_overrides: dict | None = None) -> dict[str, str]:
        """The variables a spawn of ``manifest`` adds to the daemon's env:
        injected credentials, the locate card's PATH and variables, and
        params delivered by environment. The transports merge it over
        ``os.environ``. Shared by ``get_adapter_config`` and ``launch_env``
        (spec 212 §7.3), so a status probe and a spawn see one env."""
        slug = manifest.slug
        # Build env from manifest credentials + overrides
        env: dict[str, str] = {}
        location = self._override_for(slug) if slug in self._override_hits else None
        for cred in manifest.setup.credentials:
            if cred.type == "model_provider":
                # Only the key for the configured model's provider, under the
                # CLI's own env var — never every saved card key, never argv.
                model = self._configured_model(slug)
                env_var, key = self._card_key_for_model(cred, model) if model else ("", "")
                if key:
                    env[env_var] = key
                continue
            value = (credential_overrides or {}).get(cred.key)
            if value is None and self._credential_store is not None:
                value = self._credential_store.get(cred.key)
            if value is None:
                value = os.environ.get(cred.env_var or cred.key, "")
            if value and cred.env_var:
                env[cred.env_var] = value

        # The locate card: the user's PATH entries go in front of the
        # daemon's PATH for this spawn, and the variables the agent asked
        # for ride along — under a credential the manifest injects, never
        # over it.
        if location is not None:
            if location.get("path_prepend"):
                env["PATH"] = self._prepend_path(list(location["path_prepend"]))
            for name, value in (location.get("env") or {}).items():
                if value and name not in env:
                    env[name] = value

        # Params delivered by environment (dsh's DSH_PERMISSION_MODE). Never
        # over a credential the manifest injects.
        if self._sub_agent_config_store is not None:
            build_env = getattr(self._sub_agent_config_store, "build_extra_env", None)
            if callable(build_env):
                try:
                    for name, value in (build_env(slug) or {}).items():
                        env.setdefault(name, value)
                except Exception:
                    logger.warning("Failed to build sub-agent env for %s",
                                   slug, exc_info=True)
        return env

    def _finish_adapter_config(self, manifest: AgentManifest, binary: str,
                               project_workspace: str, env: dict,
                               extra_args: list[str]) -> dict:
        slug = manifest.slug
        # ACP session options (dsh's reasoning_effort) and what the rendered
        # file would copy from the user's own setup of the agent: neither is
        # argv or env, but both decide what a spawn runs with.
        acp_config_options: dict[str, str] = {}
        if self._sub_agent_config_store is not None:
            build_options = getattr(self._sub_agent_config_store,
                                    "build_acp_config_options", None)
            if callable(build_options):
                try:
                    acp_config_options = dict(build_options(slug) or {})
                except Exception:
                    logger.warning("Failed to build ACP config options for %s",
                                   slug, exc_info=True)
        composition_inputs = None
        mirror_spec = getattr(manifest.runtime, "config_mirror", None)
        if mirror_spec:
            from agent_os.agents.composition import (
                acp_model_value, effective_model, read_mirror,
            )
            from agent_os.daemon_v2.sub_agent_config_store import resolve_params
            composition_inputs = read_mirror(mirror_spec)[2]
            # The patch sets the model a NEW session boots with; a resumed one
            # keeps the model recorded in it (dsh's own rule). Switching it
            # in-session through dsh's ACP ``model`` option makes every spawn
            # run the model Settings shows — applied only if dsh offers it.
            pair = effective_model(manifest, resolve_params(
                slug, self._sub_agent_config_store))
            if pair is not None:
                acp_config_options.setdefault("model", acp_model_value(pair))

        return {
            "command": binary,
            "args": list(manifest.runtime.args) + extra_args,
            "acp_config_options": acp_config_options,
            "composition_inputs": composition_inputs,
            "workspace": project_workspace,
            "approval_patterns": [
                p.get("regex", "") for p in manifest.runtime.approval_patterns
            ],
            "env": env,
            "network_domains": list(manifest.permissions.network_domains),
            "interactive": manifest.runtime.interactive,
        }

    def fingerprint_config(self, slug: str, config_dict: dict) -> str:
        """``spawn_fingerprint`` of a config built by ``get_adapter_config``."""
        params: dict = {}
        if self._sub_agent_config_store is not None:
            try:
                params = dict(self._sub_agent_config_store.get(slug) or {})
            except Exception:
                logger.warning("Failed to read sub-agent params for %s",
                               slug, exc_info=True)
        return spawn_fingerprint(config_dict, params)

    def spawn_fingerprint(self, slug: str, project_workspace: str) -> str | None:
        """What a spawn of ``slug`` would be launched with right now, or None
        when no config can be built (binary gone, unknown agent)."""
        try:
            config_dict = self.get_adapter_config(
                slug=slug, project_workspace=project_workspace)
        except ValueError:
            return None
        return self.fingerprint_config(slug, config_dict)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_check_command(self, command: str,
                           env: dict[str, str] | None = None) -> str | None:
        """Run a check command and return its stripped stdout, or None on failure."""
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                env=env,
                creationflags=win_no_window_flags(),
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            pass
        return None

    def _check_single_dependency(
        self, check_command: str, min_version: str | None
    ) -> bool:
        """Run a single dependency check_command.

        Returns True if the command succeeds (and version >= min_version if specified).
        A check that runs out of time says nothing about the dependency, so it
        does not count as missing: a slow first start must not turn a working
        agent off. If it really is missing, the agent's own start says so.
        """
        started = time.monotonic()

        def log(level: int, outcome: str) -> None:
            logger.log(level, "dependency check `%s`: %s (%.1fs)",
                       check_command, outcome, time.monotonic() - started)

        try:
            result = subprocess.run(
                check_command,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                creationflags=win_no_window_flags(),
            )
            if result.returncode != 0:
                log(logging.INFO, f"exit code {result.returncode}")
                return False
            if min_version and result.stdout.strip():
                detected = self._extract_version(result.stdout.strip())
                if detected and not self._version_gte(detected, min_version):
                    log(logging.INFO, f"{detected} is older than {min_version}")
                    return False
            log(logging.DEBUG, "ok")
            return True
        except subprocess.TimeoutExpired:
            log(logging.WARNING, "timed out, not counted as missing")
            return True
        except OSError as exc:
            log(logging.INFO, f"could not run: {exc}")
            return False

    @staticmethod
    def _extract_version(raw: str) -> str | None:
        """Extract a version number from command output like 'v20.11.0'."""
        import re
        match = re.search(r"(\d+\.\d+\.\d+)", raw)
        return match.group(1) if match else None

    @staticmethod
    def _version_line(raw: str) -> str:
        """The line of ``--version`` output that carries the version.

        CLIs print notices around it (Gemini on Windows: "Rename failed with
        EPERM, retrying…"; Node: ExperimentalWarning), and the card shows
        this string as-is.
        """
        import re
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        for ln in lines:
            if re.search(r"\d+\.\d+", ln):
                return ln
        return lines[0] if lines else raw

    @staticmethod
    def _version_gte(detected: str, minimum: str) -> bool:
        """Simple version comparison: is detected >= minimum?"""
        def parts(v: str) -> list[int]:
            try:
                return [int(x) for x in v.split(".")]
            except ValueError:
                return [0]
        return parts(detected) >= parts(minimum)

    def _build_actions(
        self,
        manifest: AgentManifest,
        installed: bool,
        missing_deps: list[str],
        missing_creds: list[str],
        update_needed: bool = False,
    ) -> list[SetupAction]:
        """Build the list of setup actions needed."""
        actions: list[SetupAction] = []
        current_os = detect_os()

        # Spec 116 D4: an installed CLI older than the floor. Listed before
        # the credential actions — a too-old CLI cannot be logged in through
        # Orbital, so the update is the step that unblocks everything else.
        if update_needed:
            actions.append(SetupAction(
                action="update_agent",
                label=manifest.setup.update_label or f"Update {manifest.name}",
                command=manifest.setup.update_command,
                blocking=True,
            ))

        # Missing dependencies
        for dep in manifest.setup.dependencies:
            if dep.name in missing_deps:
                install_cmd = dep.install.get(current_os)
                actions.append(SetupAction(
                    action="install_dependency",
                    label=f"Install {dep.name}" + (
                        f" {dep.min_version}+" if dep.min_version else ""
                    ),
                    command=install_cmd,
                    blocking=True,
                ))

        # Agent not installed
        if not installed and manifest.setup.install_command:
            actions.append(SetupAction(
                action="install_agent",
                label=f"Install {manifest.name}",
                command=manifest.setup.install_command,
                blocking=True,
            ))

        # Missing credentials
        for key in missing_creds:
            # Find the credential from manifest
            cred_obj = None
            label = key
            for cred in manifest.setup.credentials:
                if cred.key == key:
                    cred_obj = cred
                    label = cred.label or key
                    break
            if cred_obj and cred_obj.type == "oauth_cli":
                actions.append(SetupAction(
                    action="run_cli_auth",
                    label=cred_obj.setup_label or f"Authenticate {label}",
                    command=cred_obj.setup_command or None,
                    blocking=True,
                ))
            else:
                actions.append(SetupAction(
                    action="configure_credential",
                    label=f"Set {label}",
                    command=None,
                    blocking=True,
                ))

        return actions
