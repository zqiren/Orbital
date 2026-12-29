# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Global settings store. Persists to {data_dir}/settings.json.

Spec 082 — credential cards. A *card* is one complete working LLM setup
(provider + endpoint choice + key + model), created with the form users
already know and verified on save. Cards live here as
``credential_cards: [...]`` plus ``default_card_id``; the raw keys live in
the OS keychain, one item per card (``CardKeyStore``). Everything that used
to hold credentials — the single global slot, the four-field per-project
override, every fallback entry — now holds a card id instead, so there is
nothing left to pair wrongly.
"""

import json
import logging
import math
import os
import threading
from contextlib import contextmanager
import time
import sys
import shutil
from datetime import datetime, timezone
from typing import Callable
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from agent_os.agent.token_utils import estimate_text_tokens
from agent_os.daemon_v2.credential_store import ENV_CARD_ID, CardKeyStore
from agent_os.onboarding import history_paths
from agent_os.utils.atomic_write import atomic_write_text, read_bytes, sweep_stray_temps
from agent_os.utils.text_io import decode_lenient, read_user_file

logger = logging.getLogger(__name__)


from agent_os.providers_auth.token_cards import parse_bundle  # noqa: E402


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Distinguishes "leave default_card_id alone" from "set it to None".
_KEEP = object()


def _new_card_id() -> str:
    return "card_" + uuid4().hex[:8]


def mask_key(key: str | None) -> str:
    """First 4 + '...' + last 4, '****' for short keys, '' for none.

    The one masking rule for every surface (cards, the derived ``llm``
    block, TokenDance's legacy response fields) so a key can never leak
    through a surface that forgot to mask.
    """
    if not key:
        return ""
    return key[:4] + "..." + key[-4:] if len(key) > 8 else "****"


class FallbackModelConfig(BaseModel):
    """One entry of the GLOBAL fallback chain — a reference to a card.

    Spec 082 §3.3: fallback entries no longer carry their own
    provider/model/key/endpoint. Legacy five-field entries still LOAD (extra
    keys ignored) and are converted to cards by the one-shot migration.
    """
    model_config = ConfigDict(extra="ignore")

    card_id: str = ""


class CredentialCard(BaseModel):
    """A saved, verified working credential setup (spec 082 §3.1).

    ``model`` is part of the identity: a different model is a different card
    (D1). A MIGRATED card may carry ``model == ""`` and is flagged "needs a
    model" via ``last_error`` until the user edits one in — the key is
    preserved either way (D7).
    """
    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    id: str
    name: str = ""
    provider: str = "custom"
    # Endpoint choice for a registry provider; ignored for "custom".
    region: str = "global"
    # Set for provider == "custom"; also preserved for a MIGRATED endpoint
    # that matches neither of the registry's two URLs for its provider.
    base_url: str | None = None
    sdk: str | None = None
    model: str = ""
    created_at: str = ""
    verified_at: str | None = None
    last_used_at: str | None = None
    # {"status": int|null, "code": str, "message": str, "at": iso} — written
    # by the save test, a manual Test, and the loop on 401/402/403. Displayed,
    # never acted on (spec 072 D2).
    last_error: dict | None = None


class GlobalLLMSettings(BaseModel):
    """Pre-cards global LLM block.

    Retained ONLY so a settings.json written before spec 082 still loads and
    can be migrated. Every field is dropped from disk on the first save after
    migration; ``get_masked`` serves a DERIVED ``llm`` block built from the
    default card instead.
    """
    model_config = ConfigDict(extra="ignore")

    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    sdk: str = "openai"
    provider: str = "custom"
    fallback_models: list[FallbackModelConfig] = []


# Default FX pair rates. User-editable, static — NEVER fetched live. Keyed
# "{TARGET}_per_{BASE}". Only USD↔CNY is meaningful today.
DEFAULT_FX_RATES: dict[str, float] = {"CNY_per_USD": 7.2}


class GlobalSettings(BaseModel):
    llm: GlobalLLMSettings = GlobalLLMSettings()
    # Spec 082. ``None`` means "never migrated" and is the one-shot marker the
    # migration reads; after it runs the field is always a list (possibly
    # empty), so deleting every card can never re-trigger it.
    credential_cards: list[CredentialCard] | None = None
    default_card_id: str | None = None
    scratch_workspace: str | None = None
    # None (or "") resolves through ``resolve_preferences_path``.
    user_preferences_path: str | None = None
    # Spec 073 — user-level memory: agent-written facts about the user,
    # injected into every project's prompt. A SEPARATE file from
    # user_preferences.md because the prefs save is a full overwrite (D2).
    # None resolves to ~/orbital/user_memory.md wherever the path is read.
    user_memory_path: str | None = None
    user_memory_enabled: bool = True
    # Budget Piece 1, Task 4 — static FX rates for cross-currency cost totals.
    # User-editable; no live lookups anywhere. Codes/numbers only.
    fx_rates: dict[str, float] = DEFAULT_FX_RATES.copy()
    # Spec 011 — BYO Google OAuth client for connectors. Until first-party app
    # registration lands, users supply their own client id/secret here; the
    # ConnectorManager's oauth_client_provider reads these at connect time.
    connector_google_client_id: str | None = None
    connector_google_client_secret: str | None = None
    # Spec 046 — aggregate-only telemetry. Default-on with first-run disclosure
    # + Global Settings toggle; the tolerant loader means existing installs
    # pick up the default. Only daily aggregates ever transmit (see
    # agent_os/telemetry/).
    telemetry_enabled: bool = True
    # First-run wizard: the user chose "Skip for now — talk to my agents
    # directly" instead of giving Orbital its own LLM key. The wizard gate is
    # ``!llm.api_key_set && !setup.api_key_skipped``. Saving a key later does
    # not reset it — once a key exists the flag is simply irrelevant.
    setup_api_key_skipped: bool = False
    # Spec 138: sub-agent slugs unchecked in the wizard's Agents step. Seeds
    # each NEW project's ``disabled_sub_agents``; per-project settings win
    # and existing projects are untouched. Nothing is uninstalled.
    sub_agents_hidden: list[str] = []
    # The interface language the app last reported (``en`` | ``zh``) and the
    # device's preferred languages (``navigator.languages``). Per device, so
    # the last report wins. Onboarding prompts hand them to the agent, which
    # picks the language it speaks (``onboarding.user_language``).
    ui_language: str | None = None
    ui_languages: list[str] = []


# ---------------------------------------------------------------------------
# Card endpoint resolution
# ---------------------------------------------------------------------------

_REGISTRY = None


def _registry():
    global _REGISTRY
    if _REGISTRY is None:
        from agent_os.config.provider_registry import ProviderRegistry

        _REGISTRY = ProviderRegistry()
    return _REGISTRY


def provider_display_name(provider: str, registry=None) -> str:
    """The registry's display name for ``provider``, else the key itself."""
    data = (registry or _registry()).get_provider_data(provider) or {}
    return data.get("display_name") or provider


def default_card_name(provider: str, model: str, registry=None) -> str:
    """"<Provider display name> · <model>" — the default card name."""
    display = provider_display_name(provider, registry)
    return f"{display} · {model}" if model else display


def card_display_name(card: CredentialCard, registry=None) -> str:
    """The name the user sees for ``card``: its own, else the default."""
    return card.name or default_card_name(card.provider, card.model, registry)


def resolve_card_endpoint(card: CredentialCard, registry=None) -> tuple[str | None, str]:
    """Return ``(base_url, sdk)`` for ``card`` — the endpoint half of §3.4.

    A card's OWN ``base_url`` wins: that is the Custom/self-hosted escape
    hatch, and also how the migration preserves an endpoint that matches
    neither of the registry's two URLs for its provider. Otherwise the
    registry answers by region.
    """
    reg = registry or _registry()
    data = reg.get_provider_data(card.provider) or {}
    if card.base_url:
        base = card.base_url
    elif card.region == "china" and data.get("china_base_url"):
        base = data["china_base_url"]
    else:
        base = data.get("base_url")
    sdk = card.sdk or data.get("sdk") or "openai"
    return base, sdk


def region_for_base_url(provider: str, base_url: str | None,
                        registry=None) -> tuple[str, str | None]:
    """Classify a legacy ``base_url`` into ``(region, preserved_base_url)``.

    A URL equal to the registry's global or China endpoint becomes a region
    choice and is dropped from the card (so a later registry update moves the
    card with it). Anything else — a gateway, a proxy, a self-hosted box — is
    preserved verbatim on the card, because guessing it away would silently
    repoint a working setup.
    """
    reg = registry or _registry()
    data = reg.get_provider_data(provider) or {}
    if provider == "custom":
        return "global", base_url
    if not base_url:
        return "global", None
    trimmed = base_url.rstrip("/")
    china = (data.get("china_base_url") or "").rstrip("/")
    glob = (data.get("base_url") or "").rstrip("/")
    if china and trimmed == china:
        return "china", None
    if glob and trimmed == glob:
        return "global", None
    return "global", base_url


@contextmanager
def _migration_lock(data_dir: str, timeout: float = 60.0):
    """Hold an exclusive OS lock for the whole credential-card migration.

    Two daemons can start in the same second — the PID file lets a racer
    through whenever the recorded PID is dead, and on 2026-09-04 two instances
    started 377 ms apart on a user's machine. Both ran this one-shot
    migration. Each minted its OWN card ids, wrote Keychain items under them,
    and saved its own settings; the last writer won, so the surviving
    settings.json named one instance's ids while the Keychain held the
    other's. Every lookup missed, and because each instance's own writes
    succeeded, nothing logged an error. Meanwhile the plaintext project keys
    had already been stripped from projects.json — the only remaining copy.

    Blocking, not try-lock: the second instance must WAIT and then re-read, so
    it observes the first one's cards and returns without migrating. A
    timeout bounds the wait, because a dead holder must not wedge startup.
    """
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, ".migration.lock")
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    acquired = False
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                if sys.platform == "win32":
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    logger.warning(
                        "card migration: lock still held after %.0fs; proceeding "
                        "without it", timeout,
                    )
                    break
                time.sleep(0.1)
        yield acquired
    finally:
        if acquired:
            try:
                if sys.platform == "win32":
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


# ---------------------------------------------------------------------------
# Safe persistence (2026-11-16 data loss)
# ---------------------------------------------------------------------------
#
# Four browsers loaded the app at once; each load sends
# ``PUT /settings/ui-language``. The store wrote with a truncating
# ``open(path, "w")`` and answered any failed read with a fresh default
# ``GlobalSettings()``, and the route read on the event loop while other
# requests wrote from worker threads. A read that caught the file truncated
# got defaults, set the language on them and wrote them back: every credential
# card, the default card and the skip flag were gone, and the app fell back to
# onboarding. Three rules make that impossible:
#
# 1. A write goes to a temp file in the same directory, is fsynced, then
#    ``os.replace``d into place: a reader sees the old file or the new one,
#    and an interrupted write leaves the old file untouched.
# 2. Nothing ever writes over a file it could not read. A file that exists
#    but is not JSON (disk damage, a hand edit) is renamed aside to
#    ``settings.json.unreadable-<timestamp>`` — kept byte for byte, never
#    deleted — and the store carries on as a fresh install would, so saves
#    work again. A file that cannot be OPENED (permission, I/O: possibly
#    transient) or whose JSON this version cannot load (possibly a newer
#    version's) stays where it is and every write refuses
#    (``SettingsUnreadableError``); readers still get defaults.
# 3. Every read-modify-write runs under one per-file lock (``mutate`` for the
#    plain settings, the same lock inside every card method), so concurrent
#    writers cannot drop each other's changes.

class SettingsUnreadableError(RuntimeError):
    """settings.json exists but cannot be read: nothing may be written over it."""


_PATH_LOCKS: dict[str, threading.RLock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _lock_for(path: str) -> threading.RLock:
    """One lock per settings file per process, shared by every store on it."""
    key = os.path.normcase(os.path.abspath(path))
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = _PATH_LOCKS[key] = threading.RLock()
        return lock


def _atomic_write_json(path: str, data: dict) -> None:
    """Write ``data`` as the same JSON the store always wrote, atomically."""
    atomic_write_text(path, json.dumps(data, indent=2))


def _quarantine_name(path: str) -> str:
    """A backup name beside ``path`` that no existing file uses."""
    base = f"{path}.unreadable-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    name, n = base, 1
    while os.path.lexists(name):
        name = f"{base}-{n}"
        n += 1
    return name


def resolve_preferences_path(settings) -> str:
    """Where the user's global preferences are. The one rule for the agents'
    prompts, what Settings shows and what a save writes: a save replaces the
    whole file, so it must be the file that was shown. The isinstance guard
    is for duck-typed settings in tests (MagicMock)."""
    path = getattr(settings, "user_preferences_path", None)
    if isinstance(path, str) and path:
        return path
    return os.path.join(os.path.expanduser("~"), "orbital", "user_preferences.md")


def _shown_text(path: str) -> str | None:
    """A user-owned file for ``GET /settings``, read leniently (spec 141: a
    GBK file must not 500 the page). None, "not loaded", when it exists but
    cannot be read: the page keeps that box disabled and the rest loads."""
    try:
        return read_user_file(path)
    except OSError:
        logger.warning("settings: could not read %s", path, exc_info=True)
        return None


# The file in which a user writes one agent's instructions for all projects:
# agent slug -> (name shown, its folder, file name). For Codex the base file,
# not the temporary AGENTS.override.md (spec 237).
_RULES_FILES = {
    "claude-code": ("Claude Code", history_paths.claude_dir, "CLAUDE.md"),
    "codex": ("Codex", history_paths.codex_dir, "AGENTS.md"),
}


def read_rules_file(agent: str) -> tuple[str, str]:
    """Path and text of ``agent``'s rules file, with the line endings it has.
    The text is "" when the file is missing or holds only spaces."""
    _name, folder, filename = _RULES_FILES[agent]
    path = os.path.join(folder(), filename)
    try:
        with open(path, "rb") as f:
            text = decode_lenient(f.read(), path)[0]
    except OSError:
        text = ""
    return path, text if text.strip() else ""


def _rules_files() -> list[dict]:
    """The rules files that hold text, for Settings: never the text itself,
    because screens with no use for it fetch the same answer."""
    found = []
    for agent, (name, _folder, _filename) in _RULES_FILES.items():
        path, text = read_rules_file(agent)
        if text:
            found.append({"agent": agent, "name": name, "path": path,
                          "tokens": math.ceil(estimate_text_tokens(text))})
    return found


class SettingsStore:
    """Read/write global settings from a JSON file, and own the card list."""

    def __init__(self, data_dir: str, credential_store=None,
                 project_store=None, card_key_store=None, migrate: bool = True):
        self._path = os.path.join(data_dir, "settings.json")
        self._data_dir = data_dir
        # Held by every read and every read-modify-write of this file.
        self._lock = _lock_for(self._path)
        # The last unreadable-file signature logged, so a storm of requests
        # against a broken file logs it once, not once per request.
        self._unreadable_logged: tuple | None = None
        sweep_stray_temps(self._path)
        self._credential_store = credential_store
        self._project_store = project_store
        # Every key write goes through ``_cards.set``/``delete``; the wrapper
        # drops that card's ``has_key`` answer so the cache never outlives a
        # write made through this store.
        self._has_key_cache: dict[str, tuple[bool, float]] = {}
        self._cards = _InvalidatingKeys(
            card_key_store if card_key_store is not None else CardKeyStore(),
            self._has_key_cache,
        )
        # The pre-cards single-slot API (PUT /settings/api-key and friends)
        # is a shim over the DEFAULT card; wiring it here means no call site
        # has to know about the back-reference.
        if credential_store is not None and hasattr(credential_store, "bind_settings_store"):
            credential_store.bind_settings_store(self)
        if migrate:
            try:
                # Under an exclusive lock, and the "already migrated?" check
                # re-runs INSIDE it: a racing daemon that waited here must see
                # the winner's cards and do nothing, or both mint their own ids
                # and the surviving settings name cards whose keys were written
                # by the other process (the 2026-09-04 data loss).
                # An unreadable settings.json raises out of the strict read
                # here: it is not "never migrated", and it stays untouched.
                with _migration_lock(self._data_dir), self._lock:
                    self.migrate_to_cards()
            except Exception:
                logger.exception(
                    "credential-card migration failed; leaving settings untouched"
                )

    # -- plain settings -------------------------------------------------

    def get(self) -> GlobalSettings:
        """The settings, for READING. Defaults when the file is absent — and
        also when it is unreadable, so the daemon keeps serving; that answer
        must never be written back, which is why every write path reads
        through ``_read_raw``/``_settings_for_write`` instead."""
        try:
            return self._settings_for_write()
        except SettingsUnreadableError:
            return GlobalSettings()

    def mutate(self, fn: Callable[[GlobalSettings], bool | None]) -> GlobalSettings:
        """One atomic read-modify-write of the plain settings.

        ``fn`` edits the settings it is handed in place; returning ``False``
        means "nothing changed" and skips the write. The read, ``fn`` and the
        write all run under the file's lock, so no other writer in this
        process can slip in between. Raises ``SettingsUnreadableError`` (and
        writes nothing) when the file exists but cannot be read. Returns the
        settings as they now stand.
        """
        with self._lock:
            settings = self._settings_for_write()
            if fn(settings) is False:
                return settings
            self._write_settings(settings)
            return settings

    def update(self, settings: GlobalSettings) -> None:
        """Replace the plain settings wholesale. Prefer ``mutate``: a caller
        that read settings earlier and writes them here can still overwrite
        a change made in between. Refuses over an unreadable file."""
        with self._lock:
            self._settings_for_write()  # the unreadable-file gate
            self._write_settings(settings)

    def _write_settings(self, settings: GlobalSettings) -> None:
        data = settings.model_dump()
        # Legacy LLM fields are dropped on save (§3.7 step 5). The block itself
        # stays so a rollback still parses the file.
        data["llm"] = {"fallback_models": data.get("llm", {}).get("fallback_models", [])}
        self._write_raw(data)

    def _settings_for_write(self) -> GlobalSettings:
        """Strict parse: a file this version cannot read (a newer version's
        shape, a hand edit) is unreadable, not "default settings"."""
        with self._lock:
            raw = self._read_raw()
            try:
                return GlobalSettings(**raw)
            except Exception as exc:
                raise self._unreadable(exc) from exc

    def _read_raw(self) -> dict:
        """The file's JSON object, ``{}`` when there is none.

        Every caller writes back what it read, so a file that could not be
        opened raises ``SettingsUnreadableError`` rather than looking like an
        empty one. A file that opened but is not a JSON object is moved aside
        first (``_quarantine``), so ``{}`` then truly means "no file here".
        """
        with self._lock:
            try:
                blob = read_bytes(self._path)
            except FileNotFoundError:
                return {}
            except OSError as exc:
                # Permission or I/O: possibly transient, and the bytes may be
                # fine. Never moved, never written over.
                raise self._unreadable(exc) from exc
            try:
                data = json.loads(blob.decode("utf-8-sig"))
                if not isinstance(data, dict):
                    raise ValueError(
                        f"top level is {type(data).__name__}, not an object")
            except ValueError as exc:
                self._quarantine(exc)
                return {}
            return data

    def _quarantine(self, exc: BaseException) -> None:
        """Rename an unparseable settings.json aside, keeping its bytes.

        With atomic writes nothing Orbital does leaves such a file; it is
        disk damage or a hand edit. Staying stuck on it (every save refused,
        the app parked in onboarding) helps nobody; the user's bytes are kept
        under a name no other file has, and the store goes on as a fresh
        install. If the rename fails the file stays and writes refuse.
        """
        backup = _quarantine_name(self._path)
        try:
            os.rename(self._path, backup)
        except FileNotFoundError:
            return
        except OSError as rename_exc:
            raise self._unreadable(exc) from rename_exc
        logger.error(
            "settings: %s could not be parsed (%s: %s); it was moved to %s "
            "unchanged and Orbital is starting from fresh settings. Restore "
            "it by hand if it holds anything you need.",
            self._path, type(exc).__name__, exc, backup,
        )

    def _write_raw(self, data: dict) -> None:
        with self._lock:
            _atomic_write_json(self._path, data)

    def _unreadable(self, exc: BaseException) -> SettingsUnreadableError:
        """Build the refusal, logging it loudly once per file state."""
        try:
            st = os.stat(self._path)
            sig = (st.st_size, st.st_mtime_ns, type(exc).__name__)
        except OSError:
            sig = (None, None, type(exc).__name__)
        msg = (f"{self._path} exists but cannot be read ({type(exc).__name__}: "
               f"{exc}); it is left untouched and no setting can be saved "
               f"until it is repaired or moved aside")
        if sig != self._unreadable_logged:
            self._unreadable_logged = sig
            logger.error("settings: %s", msg)
        return SettingsUnreadableError(msg)

    # -- cards ----------------------------------------------------------

    def stored_cards(self) -> list[CredentialCard]:
        """The persisted cards, in stored order (no synthetic env card)."""
        return list(self.get().credential_cards or [])

    def _save_cards(self, cards: list[CredentialCard],
                    default_card_id=_KEEP) -> None:
        # Callers hold ``self._lock`` across the read that produced ``cards``
        # and this write; the RLock makes the nested acquire free.
        with self._lock:
            raw = self._read_raw()
            raw["credential_cards"] = [c.model_dump() for c in cards]
            if default_card_id is not _KEEP:
                raw["default_card_id"] = default_card_id
            self._write_raw(raw)

    def _cards_for_write(self) -> list[CredentialCard]:
        """The stored cards via the STRICT read, for a path that writes them
        back (``stored_cards`` answers [] for an unreadable file)."""
        return list(self._settings_for_write().credential_cards or [])

    def env_card(self) -> CredentialCard | None:
        """The synthetic read-only ``AGENT_OS_API_KEY`` card, or None (D11).

        It MIRRORS the stored default card's provider/model/endpoint, so the
        environment variable keeps meaning exactly what it always meant —
        "use this key for the global default" — rather than inventing a
        provider of its own.
        """
        if not self._cards.get(ENV_CARD_ID):
            return None
        src = self.stored_default_card()
        if src is not None:
            return CredentialCard(
                id=ENV_CARD_ID, name=src.name, provider=src.provider,
                region=src.region, base_url=src.base_url, sdk=src.sdk,
                model=src.model, created_at=src.created_at,
            )
        llm = self.get().llm
        provider = llm.provider or "custom"
        model = llm.model or ""
        region, base = region_for_base_url(provider, llm.base_url)
        return CredentialCard(
            id=ENV_CARD_ID,
            name=default_card_name(provider, model) if model else "Environment key",
            provider=provider, region=region, base_url=base,
            sdk=llm.sdk if provider == "custom" else None, model=model,
        )

    @staticmethod
    def _order_key(card: CredentialCard):
        # last_used_at desc (nulls last), then created_at asc.
        used = card.last_used_at or ""
        return (0 if used else 1, _Desc(used), card.created_at or "")

    def list_cards(self) -> list[CredentialCard]:
        """Every card the UI shows: the env card first, then recency order."""
        cards = sorted(self.stored_cards(), key=self._order_key)
        env = self.env_card()
        return ([env] if env is not None else []) + cards

    def get_card(self, card_id: str | None) -> CredentialCard | None:
        """Look up one card by id (``env`` included). None when unknown."""
        if not card_id:
            return None
        if card_id == ENV_CARD_ID:
            return self.env_card()
        for card in self.stored_cards():
            if card.id == card_id:
                return card
        return None

    # ``resolve_card`` is the name §3.4 uses; keep both so the config builder
    # reads like the spec.
    resolve_card = get_card

    def stored_default_card(self) -> CredentialCard | None:
        """The PERSISTED default card, ignoring the env override."""
        settings = self.get()
        cards = settings.credential_cards or []
        wanted = settings.default_card_id
        for card in cards:
            if card.id == wanted:
                return card
        return cards[0] if cards else None

    def default_card(self) -> CredentialCard | None:
        """The EFFECTIVE default: the env card while it exists, else stored."""
        return self.env_card() or self.stored_default_card()

    def effective_default_card_id(self) -> str | None:
        card = self.default_card()
        return card.id if card is not None else None

    def key_for(self, card_id: str | None) -> str:
        """The key for ``card_id``, or "" — the ONE key lookup.

        For a sign-in card (its secret is a token set) this is the CURRENT
        access token — what every consumer of a key sends as the bearer. It
        may be near expiry; a provider client built for the card refreshes it
        through ``self.tokens`` before each call.
        """
        raw = self.secret_for(card_id)
        bundle = parse_bundle(raw)
        if bundle is not None:
            return bundle.get("access_token") or ""
        return raw

    def secret_for(self, card_id: str | None) -> str:
        """The card's raw stored secret (a key, or a serialized token set)."""
        return self._cards.get(card_id) or "" if card_id else ""

    def token_bundle(self, card_id: str | None) -> dict | None:
        """The token set of a sign-in card, or None for an API-key card."""
        return parse_bundle(self.secret_for(card_id))

    def set_card_secret(self, card_id: str, secret: str) -> dict:
        """Replace a card's raw secret (the token broker's rotation write)."""
        if card_id == ENV_CARD_ID:
            raise ValueError("the environment card is read-only")
        return self._cards.set(card_id, secret)

    @property
    def tokens(self):
        """The per-store ``TokenBroker`` for sign-in cards (lazy)."""
        broker = getattr(self, "_token_broker", None)
        if broker is None:
            from agent_os.providers_auth.token_cards import TokenBroker

            broker = TokenBroker(self)
            self._token_broker = broker
        return broker

    def has_key(self, card_id: str | None) -> bool:
        """Whether ``card_id`` carries a non-empty key — cached.

        For callers that only need yes/no on every row of a list (project
        rows' ``manager_ready``): one Keychain read per card per
        ``_HAS_KEY_TTL_S``, instead of one per row per request. Writes made
        through this store invalidate at once; the TTL only bounds a change
        made behind the daemon's back (an item deleted in Keychain Access).
        The env card is answered from the environment, uncached.
        """
        if not card_id:
            return False
        if card_id == ENV_CARD_ID:
            return bool(self._cards.get(ENV_CARD_ID))
        now = time.monotonic()
        hit = self._has_key_cache.get(card_id)
        if hit is not None and now < hit[1]:
            return hit[0]
        value = bool(self._cards.get(card_id))
        self._has_key_cache[card_id] = (value, now + _HAS_KEY_TTL_S)
        return value

    def key_source(self, card_id: str | None) -> str:
        return self._cards.source(card_id) if card_id else "none"

    def key_for_provider(self, provider: str, region: str | None = None) -> str:
        """The key of a card serving ``provider`` on its own endpoint, or "".

        Read-only lookup for handing ONE key to a sub-agent CLI that talks to
        that provider natively (spec 087). A card with its own ``base_url``
        is passed over: its key belongs to a gateway or proxy, not to the
        provider. ``region`` narrows region-locked providers. The default card
        wins when it matches; otherwise the most recently used keyed card.
        """
        default = self.default_card()
        candidates = ([default] if default is not None else []) + self.list_cards()
        for card in candidates:
            if (card.provider != provider or card.base_url
                    or (region is not None and card.region != region)):
                continue
            key = self.key_for(card.id)
            if key:
                return key
        return ""

    def masked_card(self, card: CredentialCard,
                    default_id: str | None = None) -> dict:
        """The wire shape of a card. The raw key is NEVER in it."""
        if default_id is None:
            default_id = self.effective_default_card_id()
        raw = self.secret_for(card.id)
        bundle = parse_bundle(raw)
        key = raw if bundle is None else (bundle.get("access_token") or "")
        data = card.model_dump()
        needs_signin = bool(
            bundle is not None and isinstance(card.last_error, dict)
            and card.last_error.get("code") == "needs_signin")
        data.update({
            "key_set": bool(key),
            # A sign-in card shows its account, not a token fragment.
            "key_masked": mask_key(key) if bundle is None else "",
            "key_source": self.key_source(card.id),
            "is_default": card.id == default_id,
            "read_only": card.id == ENV_CARD_ID,
            "auth": "signin" if bundle is not None else "api_key",
            "account": ({"email": bundle.get("email") or ""}
                        if bundle is not None else None),
            "needs_signin": needs_signin,
        })
        return data

    def masked_cards(self) -> list[dict]:
        default_id = self.effective_default_card_id()
        return [self.masked_card(c, default_id) for c in self.list_cards()]

    # -- card mutation --------------------------------------------------

    def create_card(self, *, provider: str, model: str, name: str = "",
                    region: str = "global", base_url: str | None = None,
                    sdk: str | None = None, api_key: str | None = None,
                    make_default: bool | None = None) -> CredentialCard:
        """Persist a new card (and its key). The FIRST card becomes default."""
        # Refuse before touching the keychain when the file cannot be read.
        self._settings_for_write()
        card = CredentialCard(
            id=_new_card_id(),
            name=name or default_card_name(provider, model),
            provider=provider, region=region or "global",
            base_url=base_url or None,
            sdk=sdk or None,
            model=model or "",
            created_at=_now_iso(),
        )
        # The keychain write (it can take seconds) stays outside the lock;
        # the id is new, so nothing else can be touching it.
        if api_key is not None:
            self._cards.set(card.id, api_key)
        with self._lock:
            settings = self._settings_for_write()
            cards = list(settings.credential_cards or [])
            cards.append(card)
            should_default = make_default if make_default is not None else (
                settings.default_card_id is None or len(cards) == 1
            )
            self._save_cards(
                cards,
                card.id if should_default else settings.default_card_id,
            )
        return card

    def update_card(self, card_id: str, **fields) -> CredentialCard:
        """Patch a stored card. ``api_key`` (when present) replaces the key.

        The id never changes, so no project, fallback entry or session is
        touched by a re-key (D3).
        """
        if card_id == ENV_CARD_ID:
            raise ValueError("the environment card is read-only")
        api_key = fields.pop("api_key", None)

        def patched(cards: list[CredentialCard]) -> CredentialCard:
            for idx, card in enumerate(cards):
                if card.id != card_id:
                    continue
                data = card.model_dump()
                for key, value in fields.items():
                    if key in data:
                        data[key] = value
                cards[idx] = CredentialCard(**data)
                return cards[idx]
            raise KeyError(card_id)

        # Validate (unknown card, unreadable file) before the key is written,
        # as before; the keychain write itself stays outside the lock.
        patched(self._cards_for_write())
        if api_key is not None:
            self._cards.set(card_id, api_key)
        with self._lock:
            cards = self._cards_for_write()
            found = patched(cards)
            self._save_cards(cards)
        return found

    def set_card_key(self, card_id: str, api_key: str) -> dict:
        if card_id == ENV_CARD_ID:
            return {"source": "environment"}
        return self._cards.set(card_id, api_key)

    def delete_card(self, card_id: str) -> None:
        """Remove a card and its key. Referrers are re-pointed by the route."""
        if card_id == ENV_CARD_ID:
            raise ValueError("the environment card is read-only")
        with self._lock:
            settings = self._settings_for_write()
            cards = [c for c in (settings.credential_cards or [])
                     if c.id != card_id]
            default_id = settings.default_card_id
            if default_id == card_id:
                default_id = cards[0].id if cards else None
            self._save_cards(cards, default_id)
        # The key goes after the row: a refused save keeps both.
        self._cards.delete(card_id)

    def set_default_card(self, card_id: str) -> None:
        with self._lock:
            raw = self._read_raw()
            raw["default_card_id"] = card_id
            self._write_raw(raw)

    def ensure_default_card(self) -> CredentialCard:
        """The stored default card, creating an empty one if there is none.

        The ``PUT /settings/api-key`` shim needs somewhere to put a key before
        the wizard's later ``PUT /settings`` supplies provider and model.
        """
        # Check-then-create under one lock: two racing callers must not mint
        # two default cards. No keychain call happens in here.
        with self._lock:
            settings = self._settings_for_write()
            cards = settings.credential_cards or []
            for card in cards:
                if card.id == settings.default_card_id:
                    return card
            if cards:
                return cards[0]
            llm = settings.llm
            provider = llm.provider or "custom"
            region, base = region_for_base_url(provider, llm.base_url)
            return self.create_card(
                provider=provider, model=llm.model or "", region=region,
                base_url=base, sdk=llm.sdk if provider == "custom" else None,
                make_default=True,
            )

    def record_card_health(self, card_id: str, *, verified: bool = False,
                           error: dict | None = None) -> None:
        """Stamp ``verified_at`` or ``last_error`` on a card.

        A success clears the error; a failure leaves ``verified_at`` alone
        (it records when the card last WORKED, which stays true).
        """
        if not card_id or card_id == ENV_CARD_ID:
            return
        with self._lock:
            cards = self._cards_for_write()
            changed = False
            for idx, card in enumerate(cards):
                if card.id != card_id:
                    continue
                data = card.model_dump()
                if verified:
                    data["verified_at"] = _now_iso()
                    data["last_error"] = None
                else:
                    data["last_error"] = error
                cards[idx] = CredentialCard(**data)
                changed = True
                break
            if changed:
                self._save_cards(cards)

    def touch_card_used(self, card_id: str | None) -> None:
        """Write ``last_used_at`` — once per run, at session start (§3.5)."""
        if not card_id or card_id == ENV_CARD_ID:
            return
        with self._lock:
            cards = self._cards_for_write()
            for idx, card in enumerate(cards):
                if card.id != card_id:
                    continue
                data = card.model_dump()
                data["last_used_at"] = _now_iso()
                cards[idx] = CredentialCard(**data)
                self._save_cards(cards)
                return

    # -- the derived masked view ----------------------------------------

    def _derived_llm(self) -> dict:
        """The pre-cards ``llm`` block, DERIVED from the default card.

        Kept for one release so ``App.tsx``, ``SubAgentSettings.tsx`` and any
        older SPA against a newer daemon keep reading provider/model/key
        status where they always did (§3.8, risk "two SPAs, one daemon").
        """
        card = self.default_card()
        settings = self.get()
        if card is None:
            return {
                "provider": "custom", "model": "", "base_url": None,
                "sdk": "openai", "api_key_set": False, "api_key_masked": "",
                "api_key_source": "none", "fallback_models": [],
            }
        base_url, sdk = resolve_card_endpoint(card)
        key = self.key_for(card.id)
        fallbacks = []
        for entry in (settings.llm.fallback_models or []):
            ref = self.get_card(entry.card_id)
            fallbacks.append({
                "card_id": entry.card_id,
                "provider": ref.provider if ref else None,
                "model": ref.model if ref else None,
            })
        return {
            "provider": card.provider,
            "model": card.model,
            "base_url": base_url,
            "sdk": sdk,
            "api_key_set": bool(key),
            "api_key_masked": mask_key(key),
            "api_key_source": self.key_source(card.id),
            "fallback_models": fallbacks,
        }

    def get_masked(self) -> dict:
        """Settings for the frontend: cards + the derived ``llm`` block."""
        settings = self.get()
        data = settings.model_dump()
        data["credential_cards"] = self.masked_cards()
        data["default_card_id"] = self.effective_default_card_id()
        data["llm"] = self._derived_llm()
        # Wire shape of the wizard skip flag (contract: a top-level ``setup``
        # block), not a flat settings field.
        data["setup"] = {
            "api_key_skipped": bool(data.pop("setup_api_key_skipped", False)),
        }

        data["user_preferences_content"] = _shown_text(resolve_preferences_path(settings))
        data["rules_files"] = _rules_files()

        # Read user memory file content (spec 073). The file is
        # agent-written and normally exists at the DEFAULT path before the
        # user ever saves anything from Settings, so resolve the default here
        # rather than requiring user_memory_path to have been set.
        memory_path = data.get("user_memory_path") or os.path.join(
            os.path.expanduser("~"), "orbital", "user_memory.md")
        data["user_memory_content"] = _shown_text(memory_path)

        return data

    # -- migration (§3.7) -----------------------------------------------

    def migrate_to_cards(self) -> dict | None:
        """One-shot, idempotent, lossless migration to credential cards.

        Runs at construction — before any route serves — and is marked done by
        writing ``credential_cards`` (a list, possibly empty). Deleting every
        card afterwards can therefore never re-trigger it.

        Returns a summary dict when it ran, else None.
        """
        raw = self._read_raw()
        if raw.get("credential_cards") is not None:
            return None

        projects = self._project_store.list_projects() if self._project_store else []
        llm = raw.get("llm") or {}
        legacy_key = self._cards.get_legacy()
        had_anything = bool(
            raw or legacy_key
            or any(p.get("api_key") or p.get("model") for p in projects)
        )
        self._backup_before_migration(bool(had_anything))

        registry = _registry()
        cards: list[CredentialCard] = []
        # (provider, model, region, base_url, key) -> card id, so a shared key
        # never mints two identical cards.
        by_shape: dict[tuple, str] = {}
        key_writes: dict[str, str] = {}

        def mint(provider: str, model: str, base_url: str | None,
                 sdk: str | None, key: str, name: str,
                 error: dict | None = None) -> CredentialCard:
            region, kept_base = region_for_base_url(provider, base_url, registry)
            shape = (provider, model, region, kept_base, key)
            existing = by_shape.get(shape)
            if existing is not None:
                for c in cards:
                    if c.id == existing:
                        return c
            card = CredentialCard(
                id=_new_card_id(), name=name, provider=provider, region=region,
                base_url=kept_base or None,
                sdk=(sdk or None) if provider == "custom" else None,
                model=model, created_at=_now_iso(), last_error=error,
            )
            cards.append(card)
            by_shape[shape] = card.id
            key_writes[card.id] = key
            return card

        # 1. Global slot -> card G.
        g_provider = llm.get("provider") or "custom"
        g_model = llm.get("model") or ""
        g_base = llm.get("base_url")
        g_sdk = llm.get("sdk") or "openai"
        g_key = legacy_key or llm.get("api_key") or ""
        global_card = None
        if g_key or g_model:
            global_card = mint(
                g_provider, g_model, g_base, g_sdk, g_key,
                default_card_name(g_provider, g_model, registry),
                error=None if g_key else _card_error(
                    "missing_api_key", "No API key — add one to use this card.",
                ),
            )

        # 2/3. Projects.
        project_updates: dict[str, dict] = {}
        # pid -> the card that now owns THIS project's own plaintext key.
        project_key_cards: dict[str, str] = {}
        for project in projects:
            pid = project.get("project_id")
            if not pid:
                continue
            p_key = project.get("api_key") or ""
            p_model = project.get("model") or ""
            p_provider = project.get("provider") or "custom"
            p_base = project.get("base_url")
            p_sdk = project.get("sdk") or "openai"
            p_name = project.get("name") or pid
            if project.get("card_id") and not p_key and not p_model:
                # Already on cards: this run follows a settings.json that
                # was moved aside as unparseable. Leave the row pointing at
                # its card, so restoring the backup by hand brings back
                # exactly what was there.
                continue
            update: dict = {"card_id": None, "migration_note": None}

            if p_key:
                # 2. Its own key: always becomes a card (D7, lossless).
                base_name = default_card_name(p_provider, p_model, registry)
                card = mint(
                    p_provider, p_model, p_base, p_sdk, p_key,
                    f"{base_name} ({p_name})",
                    error=None if p_model else _card_error(
                        "missing_model",
                        "This card needs a model before it can run.",
                    ),
                )
                # Remember whose plaintext key this card now owns, so the
                # row is only stripped if that key provably landed.
                project_key_cards[pid] = card.id
                if p_model:
                    update["card_id"] = card.id
                else:
                    # Key + endpoint but no model (the launch-vid shape): the
                    # card keeps the key and is flagged, while the project runs
                    # on the default card immediately.
                    update["migration_note"] = f"card_incomplete:{card.name}"
            elif p_model:
                # 3. A model but no key of its own.
                if global_card is not None and p_provider == global_card.provider:
                    if p_model == global_card.model:
                        pass  # identical to the default: follow it
                    else:
                        card = mint(
                            p_provider, p_model, p_base or g_base, p_sdk, g_key,
                            default_card_name(p_provider, p_model, registry),
                            error=None if g_key else _card_error(
                                "missing_api_key",
                                "No API key — add one to use this card.",
                            ),
                        )
                        update["card_id"] = card.id
                else:
                    update["migration_note"] = f"needs_card:{p_provider}/{p_model}"

            # 4b. Per-project fallback entries.
            update["llm_fallback_models"] = self._migrate_fallbacks(
                project.get("llm_fallback_models"), mint, global_card, g_key,
                registry,
            )
            project_updates[pid] = update

        # 4a. Global fallback entries.
        global_fallbacks = self._migrate_fallbacks(
            llm.get("fallback_models"), mint, global_card, g_key, registry,
        )

        # Write the keys, then VERIFY each one reads back. A silent no-op
        # backend (CI's null keyring, a locked keychain) accepts a write and
        # returns nothing, so 'no exception' is not evidence the key is
        # there — only a matching read-back is.
        key_errors: dict[str, dict] = {}
        for card_id, key in key_writes.items():
            if not key:
                continue
            try:
                self._cards.set(card_id, key)
                if self._cards.get(card_id) != key:
                    raise RuntimeError("read-back did not match")
            except Exception as exc:
                logger.error(
                    "card migration: could not store the key for card %s: %s",
                    card_id, exc,
                )
                key_errors[card_id] = _card_error(
                    "keychain_error",
                    "The key could not be written to the keychain — re-enter it.",
                )
        if key_errors:
            cards = [
                c if c.id not in key_errors
                else CredentialCard(**{**c.model_dump(),
                                       "last_error": key_errors[c.id]})
                for c in cards
            ]

        # The legacy Keychain item goes only after a verified read-back.
        if legacy_key and global_card is not None:
            if self._cards.get(global_card.id) == legacy_key:
                self._cards.delete_legacy()
            else:
                logger.error(
                    "card migration: read-back of card %s did not match the "
                    "legacy key; keeping the legacy keychain item",
                    global_card.id,
                )

        # 5. Persist: cards in, legacy LLM fields out.
        #
        raw["credential_cards"] = [c.model_dump() for c in cards]
        raw["default_card_id"] = global_card.id if global_card is not None else (
            cards[0].id if cards else None
        )
        raw["llm"] = {"fallback_models": global_fallbacks}
        self._write_raw(raw)

        # Saving a project row STRIPS its legacy llm fields, including the
        # plaintext api_key (`project_store._LEGACY_LLM_FIELDS`). So a row may
        # only be saved once its key is provably readable from the keychain
        # under the new card id. A project whose write failed keeps its
        # plaintext key and its old shape: it runs on the default provider,
        # its card is flagged, and the key is still there to recover from.
        # Lossy-but-visible was the old behaviour; this is not lossy at all.
        for pid, update in project_updates.items():
            if self._project_store is None:
                continue
            blocked = project_key_cards.get(pid)
            if blocked and blocked in key_errors:
                logger.error(
                    "card migration: keeping project %s untouched — its key "
                    "could not be stored under card %s, and saving the row "
                    "would drop the only copy",
                    pid, blocked,
                )
                continue
            self._project_store.update_project(pid, update)

        summary = {
            "cards": len(cards),
            "default_card_id": raw["default_card_id"],
            "projects": len(project_updates),
        }
        if cards or project_updates:
            logger.info("credential-card migration: %s", summary)
        return summary

    @staticmethod
    def _migrate_fallbacks(entries, mint, global_card, global_key,
                           registry) -> list[dict]:
        """Turn legacy five-field fallback entries into ``{card_id}`` refs."""
        out: list[dict] = []
        for entry in (entries or []):
            if not isinstance(entry, dict):
                continue
            if entry.get("card_id"):
                out.append({"card_id": entry["card_id"]})
                continue
            model = entry.get("model") or ""
            provider = entry.get("provider") or "custom"
            if not model:
                continue
            key = entry.get("api_key") or global_key
            if (global_card is not None and provider == global_card.provider
                    and model == global_card.model and not entry.get("api_key")):
                out.append({"card_id": global_card.id})
                continue
            card = mint(
                provider, model, entry.get("base_url"), entry.get("sdk"), key,
                default_card_name(provider, model, registry),
            )
            out.append({"card_id": card.id})
        return out

    def _backup_before_migration(self, anything: bool) -> None:
        """Copy settings.json / projects.json aside before the one-shot.

        The migration deletes the legacy Keychain item and drops legacy fields;
        a byte copy of what it started from makes the whole thing recoverable
        by hand if a shape we never saw slips through.
        """
        if not anything:
            return
        for name in ("settings.json", "projects.json"):
            src = os.path.join(self._data_dir, name)
            dst = src + ".pre-cards"
            if os.path.exists(src) and not os.path.exists(dst):
                try:
                    shutil.copy2(src, dst)
                    # These hold plaintext per-project keys. copy2 preserves the
                    # source mode, which is 0644 — readable by any process
                    # running as the user. Narrow it, and never let this file
                    # reach telemetry, the relay, or a support bundle.
                    os.chmod(dst, 0o600)
                    logger.info("card migration: backed up %s -> %s", name, dst)
                except OSError:
                    logger.warning("could not back up %s before migration", src)


def _card_error(code: str, message: str, status: int | None = None) -> dict:
    return {"status": status, "code": code, "message": message, "at": _now_iso()}


# How long a ``has_key`` answer is trusted without a write through the store.
_HAS_KEY_TTL_S = 60.0


class _InvalidatingKeys:
    """The card key store, with writes dropping the ``has_key`` cache entry.

    Every other attribute (reads, the legacy single-slot helpers) passes
    straight through, so the wrapped store's behaviour is unchanged.
    """

    def __init__(self, inner, cache: dict):
        self._inner = inner
        self._cache = cache

    def set(self, card_id, key):
        try:
            return self._inner.set(card_id, key)
        finally:
            self._cache.pop(card_id, None)

    def delete(self, card_id):
        try:
            return self._inner.delete(card_id)
        finally:
            self._cache.pop(card_id, None)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _Desc:
    """Sort helper: reverse ordering for a string key inside a tuple."""

    __slots__ = ("value",)

    def __init__(self, value: str):
        self.value = value

    def __lt__(self, other):
        return self.value > other.value

    def __eq__(self, other):
        return self.value == other.value
