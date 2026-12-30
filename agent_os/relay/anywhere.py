# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reaching this computer from any network, for the owner's phones and for
People (spec 211, amended by spec 240).

Turning it on: make (once) this machine's key pair and address, connect to the
relay, get a certificate for the address from a public certificate authority
(DNS-01, answered through the relay's DNS for this name only), then serve the
address: every phone connection the relay routes here ends TLS on this
machine. If the certificate cannot be had it fails; there is no readable
fallback.

There is no switch. The rule (spec 240 section 5.1): access is wanted while

1. an any-network phone is paired, or
2. an unexpired any-network code exists (a QR on screen, a move in progress), or
3. a request for a code is being served, or
4. People has a person or an open invite (their computers call this one).

Otherwise it is off: no relay connection, no certificate request. The key and
the certificate stay on disk, so the next turn-on is fast. The only thing that
turns it on is this computer asking for a code (:meth:`AnywhereManager.serve_code`),
making or joining an invite (:meth:`AnywhereManager.turn_on`) or, at launch, a
paired any-network phone, a person or an open invite. The rule is checked
(:meth:`AnywhereManager.check`) at launch, when a phone is paired or removed,
when a person is added or removed, when the earliest code or invite expires,
and when a turn-on attempt ends.

A failed turn-on is retried by the daemon only while 1 or 4 holds, on the
renewal schedule (``RENEW_RETRY_S``).

With no relay and phone domain configured (``AGENT_OS_PHONE_RELAY`` and
``AGENT_OS_PHONE_DOMAIN``, which the desktop shell sets from its built-in
values), the feature is absent: never an outbound connection.

Everything lives in ``<data dir>/phone_anywhere/``: ``machine_key.pem``
(the identity), ``acme_account.pem``, ``cert.pem`` + ``cert_key.pem`` (0600),
``state.json`` (``enabled``: an any-network phone is paired, which is what
v0.29.0 and earlier read as the switch; the serials this machine requested, a
certificate-log warning, consecutive failed renewals and when the last one
failed, so the retry backoff survives a restart).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

from agent_os.relay import acme as acme_mod
from agent_os.relay import identity as identity_mod
from agent_os.relay.client import RelayPipe
from agent_os.relay.endpoint import TlsEndpoint

logger = logging.getLogger(__name__)

FOLDER = "phone_anywhere"
STATE_FILE = "state.json"
CERT_FILE = "cert.pem"
CERT_KEY_FILE = "cert_key.pem"

OFF, TURNING_ON, ON, FAILED = "off", "turning_on", "on", "failed"

# Wait after the 1st, 2nd, 3rd, 4th-and-later consecutive failed renewal
# (Let's Encrypt's integration guide: back off, at most once a day).
RENEW_RETRY_S: tuple[float, ...] = (60.0, 600.0, 6000.0, 86400.0)
_DEFAULT_RENEW_CHECK_S = 12 * 3600.0

_sleep = asyncio.sleep      # the renew loop's and the timers' sleep (tests run it on a fake clock)


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _host_port(value: str, default_port: int) -> tuple[str, int]:
    if value.count(":") == 1:
        host, _, port = value.partition(":")
        if port.isdigit():
            return host.lower(), int(port)
    return value.lower(), default_port


@dataclass
class AnywhereConfig:
    relay_host: str
    relay_port: int
    zone: str
    connect_addr: tuple[str, int] | None = None
    relay_ca: str | None = None
    acme_directory: str = acme_mod.LETS_ENCRYPT
    acme_verify: bool | str = True
    ct_url: str | None = None
    renew_check_s: float = _DEFAULT_RENEW_CHECK_S
    renew_retry_s: tuple[float, ...] = RENEW_RETRY_S
    ct_check_s: float = 6 * 3600
    connect_timeout_s: float = 25.0      # a connection that hangs; refused ones end the wait sooner

    @classmethod
    def from_env(cls) -> "AnywhereConfig | None":
        """None when this build has no relay or phone domain (feature absent).

        ``AGENT_OS_PHONE_RELAY_CONNECT``, ``AGENT_OS_PHONE_RELAY_CA`` and
        ``AGENT_OS_ACME_CA_BUNDLE`` exist for local testing against a local
        relay and a test certificate authority."""
        relay = _env("AGENT_OS_PHONE_RELAY")
        zone = _env("AGENT_OS_PHONE_DOMAIN").lower().rstrip(".")
        if not relay or not zone:
            return None
        host, port = _host_port(relay.removeprefix("wss://").removeprefix("https://").rstrip("/"), 443)
        connect = _env("AGENT_OS_PHONE_RELAY_CONNECT")
        ct = _env("AGENT_OS_PHONE_CT_URL")
        check_env = _env("AGENT_OS_PHONE_RENEW_CHECK_S")
        renew_check = float(check_env or _DEFAULT_RENEW_CHECK_S)
        retry = RENEW_RETRY_S
        if check_env:
            # Test seam: scale the schedule with the shortened check, never
            # slower than the old fixed retry under the same override.
            old = min(3600.0, max(30.0, renew_check / 4))
            scale = renew_check / _DEFAULT_RENEW_CHECK_S
            retry = tuple(min(old, max(1.0, s * scale)) for s in RENEW_RETRY_S)
        return cls(
            relay_host=host, relay_port=port, zone=zone,
            connect_addr=_host_port(connect, port) if connect else None,
            relay_ca=_env("AGENT_OS_PHONE_RELAY_CA") or None,
            acme_directory=_env("AGENT_OS_ACME_DIRECTORY") or acme_mod.LETS_ENCRYPT,
            acme_verify=_env("AGENT_OS_ACME_CA_BUNDLE") or True,
            ct_url=None if ct == "off" else (ct or "https://crt.sh/"),
            renew_check_s=renew_check,
            renew_retry_s=retry,
            ct_check_s=float(_env("AGENT_OS_PHONE_CT_CHECK_S") or 6 * 3600),
        )


class AnywhereManager:
    def __init__(self, data_dir, asgi_app, config: AnywhereConfig | None, notify=None, phones=None,
                 people=None):
        """``phones`` returns the phone store (or None): the rule reads
        "an any-network phone is paired" and the outstanding codes from it.
        ``people`` returns the People store (or None) the same way."""
        self.config = config
        self.folder = Path(data_dir) / FOLDER
        self._notify = notify or (lambda snapshot: None)
        self._phones = phones or (lambda: None)
        self._people = people or (lambda: None)
        self.state = OFF
        self.reason: str | None = None if config else "not_configured"
        self.detail: str | None = None
        self.renew_error: str | None = None
        self.identity = None
        self.pipe: RelayPipe | None = None
        self.cert: dict | None = None
        self._saved = self._read_state()
        self._tasks: list[asyncio.Task] = []       # the renewal loop and the certificate-log watcher
        self._bring_up_task: asyncio.Task | None = None
        self._expiry_timer: asyncio.Task | None = None     # the earliest code's or invite's
        self._retry_task: asyncio.Task | None = None
        self._serving = 0                # code requests being served
        self._failures = 0               # consecutive failures since it was last on
        self._lock = asyncio.Lock()
        try:
            self.identity = identity_mod.load(self.folder)
        except Exception:
            logger.warning("anywhere: the machine key could not be read", exc_info=True)
        self.endpoint = TlsEndpoint(asgi_app, lambda: self.host if self.state == ON else None)

    # -- persisted state ----------------------------------------------------

    def _read_state(self) -> dict:
        try:
            data = json.loads((self.folder / STATE_FILE).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write_state(self) -> None:
        from agent_os.utils.atomic_write import atomic_write_text
        self.folder.mkdir(parents=True, exist_ok=True)
        atomic_write_text(str(self.folder / STATE_FILE), json.dumps(self._saved, indent=2), encoding="utf-8")

    @property
    def enabled(self) -> bool:
        """On disk: an any-network phone is paired (never a code alone)."""
        return bool(self._saved.get("enabled"))

    def _set_enabled(self, value: bool) -> None:
        """Written when it changes. A failed write is logged, the value in
        memory goes back to what the disk holds (so the next check writes it
        again), and the rule carries on: the disk must not keep the tunnel up."""
        old = self.enabled
        if old == value:
            return
        self._saved["enabled"] = value
        try:
            self._write_state()
        except OSError as exc:
            self._saved["enabled"] = old
            logger.warning("anywhere: could not write %s: %s", STATE_FILE, exc)

    # -- what the UI sees ---------------------------------------------------

    @property
    def available(self) -> bool:
        return self.config is not None

    @property
    def host(self) -> str | None:
        if self.identity is None or self.config is None:
            return None
        return self.identity.host(self.config.zone)

    @property
    def address(self) -> str | None:
        return f"https://{self.host}" if self.host else None

    @property
    def relay_connected(self) -> bool:
        return bool(self.pipe and self.pipe.connected)

    def snapshot(self) -> dict:
        cert = None
        if self.cert:
            cert = {"not_after": self.cert["not_after"],
                    "renew_after": _iso(acme_mod.renew_after(self.cert["not_before"], self.cert["not_after"]))}
        return {
            "available": self.available,
            "enabled": self.enabled and self.available,
            "state": self.state if self.available else OFF,
            "reason": self.reason,
            "detail": self.detail,
            "host": self.host,
            "address": self.address,
            "relay_connected": self.relay_connected,
            "certificate": cert,
            "renew_error": self.renew_error,
            "unknown_certificate": self._saved.get("unknown_certificate"),
        }

    def _changed(self) -> None:
        try:
            self._notify(self.snapshot())
        except Exception:
            logger.debug("anywhere: change notification failed", exc_info=True)

    # -- the rule -----------------------------------------------------------

    def _paired(self) -> bool:
        store = self._phones()
        return store is not None and store.has_anywhere_phone()

    def _lasting(self) -> bool:
        """A reason that outlives a restart: a phone, a person, an open invite."""
        people = self._people()
        return self._paired() or (people is not None and people.wants_reach())

    def _expiry_wait(self) -> float | None:
        """Seconds until the earliest any-network code or open invite expires;
        None: there is neither."""
        phones, people = self._phones(), self._people()
        waits = (phones.anywhere_code_wait() if phones is not None else None,
                 people.invite_wait() if people is not None else None)
        return min((w for w in waits if w is not None), default=None)

    async def startup(self) -> None:
        if not self.available:
            return
        async with self._lock:
            self._set_enabled(self._paired())
            if self._lasting():
                self._start_bring_up()

    async def turn_on(self) -> None:
        """An invite was made or joined here: start now, or join the attempt
        that is running. Does not wait for it."""
        if not self.available:
            return
        async with self._lock:
            if self.state != ON:
                self._start_bring_up()
        await self.check()

    async def shutdown(self) -> None:
        for task in (self._bring_up_task, self._retry_task, self._expiry_timer):
            await _cancel(task)
        await self._stop_serving()

    async def check(self) -> None:
        """Apply the rule now: write ``enabled``, take access down when
        nothing wants it, keep one timer on the earliest code's or invite's
        expiry, and retry a failure while a lasting reason holds."""
        if not self.available:
            return
        async with self._lock:
            self._set_enabled(self._paired())
            lasting = self._lasting()
            if _running(self._bring_up_task):
                return                   # the attempt checks again when it ends
            wait = self._expiry_wait()
            if _running(self._expiry_timer):
                self._expiry_timer.cancel()      # an invite's can be a day away, a code's is not
            self._expiry_timer = None
            if not (lasting or self._serving or wait is not None):
                if _running(self._retry_task):
                    self._retry_task.cancel()
                self._retry_task = None
                if self.state != OFF:
                    # Off before the tunnel has finished closing (a close can
                    # take seconds): nothing reads it as on meanwhile, so the
                    # move route hands out no code and the address serves nothing.
                    self.state, self.reason, self.detail = OFF, None, None
                    await self._stop_serving()
                    if self._saved.pop("unknown_certificate", None) is not None:
                        try:
                            self._write_state()
                        except OSError as exc:
                            logger.warning("anywhere: could not write %s: %s", STATE_FILE, exc)
                    logger.info("anywhere: off (no phone, no code, no person, no invite)")
                    self._changed()
                return
            if wait is not None:
                self._expiry_timer = asyncio.ensure_future(self._expiry(wait))
            if lasting and self.state == FAILED:
                self._arm_retry()

    async def _expiry(self, wait: float) -> None:
        await _sleep(wait)
        self._expiry_timer = None
        await self.check()

    async def serve_code(self, issue):
        """This computer asks for an any-network code: turn access on (or
        join the attempt that is running), wait until a phone could really
        use a code (on, and the tunnel connected), then return ``issue()``.
        Raises :class:`AnywhereFailed` with the reason otherwise."""
        cfg = self.config
        if cfg is None:
            raise AnywhereFailed("not_configured", "no relay configured")
        self._serving += 1
        try:
            async with self._lock:
                task = self._start_bring_up() if self.state != ON else None
            if task is not None:
                # Shielded: a caller that goes away does not end the attempt
                # another caller is waiting on.
                await asyncio.shield(task)
            if self.state != ON:
                raise AnywhereFailed(self.reason or "internal", self.detail or "")
            pipe = self.pipe
            # A dropped tunnel reconnects by itself: wait for it, restart nothing.
            if not await pipe.wait_connected(cfg.connect_timeout_s, give_up=True):
                raise AnywhereFailed("relay_refused" if pipe.refused else "relay_unreachable",
                                     pipe.last_error or "no answer from the relay")
            return issue()
        finally:
            self._serving -= 1
            await self.check()

    # -- turning on ---------------------------------------------------------

    def _start_bring_up(self) -> asyncio.Task:
        """The one attempt: the running one, or a new one."""
        if not _running(self._bring_up_task):
            if _running(self._retry_task):
                self._retry_task.cancel()
            self._retry_task = None
            self.state, self.reason, self.detail = TURNING_ON, None, None
            self._bring_up_task = asyncio.ensure_future(self._attempt())
        return self._bring_up_task

    async def _attempt(self) -> None:
        await self._stop_serving()       # what the last attempt left running
        await self._bring_up()
        self._bring_up_task = None
        await self.check()

    def _arm_retry(self) -> None:
        if not _running(self._retry_task):
            self._retry_task = asyncio.ensure_future(self._retry())

    async def _retry(self) -> None:
        sched = self.config.renew_retry_s
        await _sleep(sched[min(self._failures, len(sched)) - 1])
        self._retry_task = None
        async with self._lock:
            if self.state == FAILED and self._lasting():
                self._start_bring_up()

    async def _stop_serving(self) -> None:
        """Stop the renewal loop, the certificate-log watcher and the tunnel."""
        tasks, self._tasks = self._tasks, []
        current = asyncio.current_task()
        for t in tasks:
            if t is not current:
                await _cancel(t)
        self.endpoint.clear_certificate()
        self.endpoint.close_all()
        await self._stop_pipe()

    def _fail(self, reason: str, detail: str) -> None:
        # Whether access is wanted does not change: that is the rule's.
        logger.warning("anywhere: could not turn on (%s): %s", reason, detail)
        self.state, self.reason, self.detail = FAILED, reason, detail[:500]
        self._failures += 1

    async def _bring_up(self) -> None:
        cfg = self.config
        assert cfg is not None
        self.state, self.reason, self.detail = TURNING_ON, None, None
        self._changed()
        try:
            self.identity = await asyncio.to_thread(identity_mod.load_or_create, self.folder)
            self.pipe = RelayPipe(cfg.relay_host, self.identity, self.endpoint,
                                  relay_port=cfg.relay_port, connect_addr=cfg.connect_addr,
                                  ca_file=cfg.relay_ca, on_change=self._changed)
            self.pipe.start()
            self.cert = self._load_cert()
            if self.cert is None or time.time() >= _epoch(self.cert["not_after"]) - 60:
                await self._obtain(first_time=True)
                self._clear_renew_failures()     # a new certificate starts a new schedule
            self._serve_cert()
            self.state = ON
            self._failures = 0
            logger.info("anywhere: on at %s", self.address)
            self._tasks.append(asyncio.ensure_future(self._renew_loop()))
            if cfg.ct_url:
                self._tasks.append(asyncio.ensure_future(self._ct_loop()))
        except asyncio.CancelledError:
            raise
        except acme_mod.AcmeError as exc:
            await self._stop_pipe()
            self._fail(exc.reason, exc.detail)
        except AnywhereFailed as exc:
            await self._stop_pipe()
            self._fail(exc.reason, exc.detail)
        except Exception as exc:
            logger.exception("anywhere: turning on failed")
            await self._stop_pipe()
            self._fail("internal", f"{type(exc).__name__}: {exc}")
        self._changed()

    async def _stop_pipe(self) -> None:
        if self.pipe is not None:
            await self.pipe.stop()
            self.pipe = None

    async def _obtain(self, first_time: bool) -> None:
        cfg = self.config
        assert cfg is not None and self.pipe is not None
        if not await self.pipe.wait_connected(cfg.connect_timeout_s, give_up=first_time):
            reason = "relay_refused" if self.pipe.refused else "relay_unreachable"
            raise AnywhereFailed(reason, self.pipe.last_error or "no answer from the relay")
        key = await asyncio.to_thread(acme_mod.load_or_create_account_key, self.folder)
        client = acme_mod.AcmeClient(cfg.acme_directory, key, verify=cfg.acme_verify)
        chain, key_pem = await client.issue(self.host, self.pipe.set_txt)
        info = acme_mod.certificate_info(chain)
        await asyncio.to_thread(self._save_cert, chain, key_pem)
        self.cert = info
        issued = self._saved.setdefault("issued", [])
        issued.append(info)
        del issued[:-20]
        self._write_state()
        logger.info("anywhere: certificate %s for %s, valid until %s", info["serial"], self.host,
                    info["not_after"])

    def _save_cert(self, chain: bytes, key_pem: bytes) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        identity_mod.write_private(self.folder / CERT_KEY_FILE, key_pem)
        identity_mod.write_private(self.folder / CERT_FILE, chain)

    def _load_cert(self) -> dict | None:
        try:
            chain = (self.folder / CERT_FILE).read_bytes()
            if not (self.folder / CERT_KEY_FILE).exists():
                return None
            info = acme_mod.certificate_info(chain)
        except (OSError, ValueError):
            return None
        from cryptography import x509
        leaf = x509.load_pem_x509_certificates(chain)[0]
        try:
            names = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.DNSName)
        except x509.ExtensionNotFound:
            names = []
        return info if self.host in names else None

    def _serve_cert(self) -> None:
        self.endpoint.set_certificate(str(self.folder / CERT_FILE), str(self.folder / CERT_KEY_FILE), self.host)

    # -- renewal backoff (persisted in state.json as "renew_failures") -------

    def _renew_failures(self) -> tuple[int, float]:
        rec = self._saved.get("renew_failures")
        try:
            return max(0, int(rec["count"])), float(rec["last_at"])
        except (TypeError, KeyError, ValueError):
            return 0, 0.0

    def _record_renew_failure(self) -> None:
        count, _ = self._renew_failures()
        self._saved["renew_failures"] = {"count": count + 1, "last_at": time.time()}
        self._write_state()

    def _clear_renew_failures(self) -> None:
        if self._saved.pop("renew_failures", None) is not None:
            self._write_state()

    def _next_renew_attempt(self) -> float:
        """Epoch seconds of the next renewal attempt: the certificate's renewal
        point, pushed back by the backoff after consecutive failures."""
        cfg = self.config
        assert cfg is not None
        due = acme_mod.renew_after(self.cert["not_before"], self.cert["not_after"])
        count, last_at = self._renew_failures()
        if count <= 0 or not cfg.renew_retry_s:
            return due
        last_at = min(last_at, time.time())     # a clock set back must not stall renewal
        wait = cfg.renew_retry_s[min(count, len(cfg.renew_retry_s)) - 1]
        return max(due, last_at + wait)

    async def _expired(self, reason: str) -> None:
        # Expired and not renewed: stop serving; never anything readable.
        self.endpoint.clear_certificate()
        await self._stop_pipe()
        self._fail(reason, "the certificate expired: " + (self.renew_error or "renewal kept failing"))
        if self._lasting():
            self._arm_retry()
        self._changed()

    async def _renew_loop(self) -> None:
        cfg = self.config
        assert cfg is not None
        while True:
            attempt_at = self._next_renew_attempt()
            expires = _epoch(self.cert["not_after"])
            wake = min(attempt_at, expires)
            await _sleep(max(1.0, min(cfg.renew_check_s, wake - time.time())))
            now = time.time()
            if now < attempt_at:
                if now >= expires:
                    # The backoff runs past expiry: stop serving rather than
                    # retry early.
                    await self._expired("certificate_refused")
                    return
                continue
            try:
                await self._obtain(first_time=False)
                self._serve_cert()
                self.renew_error = None
                self._clear_renew_failures()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.renew_error = f"{getattr(exc, 'reason', type(exc).__name__)}: {exc}"[:300]
                self._record_renew_failure()
                logger.warning("anywhere: renewal failed (%d in a row): %s",
                               self._renew_failures()[0], self.renew_error)
                if time.time() >= expires:
                    await self._expired(getattr(exc, "reason", "certificate_refused"))
                    return
            self._changed()

    async def _ct_loop(self) -> None:
        from agent_os.relay.ct_watch import unknown_certificates
        cfg = self.config
        assert cfg is not None and cfg.ct_url
        while True:
            known = [c.get("serial", "") for c in self._saved.get("issued", [])]
            found = await unknown_certificates(self.host, known, cfg.ct_url)
            if found:
                first = found[0]
                if self._saved.get("unknown_certificate", {}).get("serial") != first["serial"]:
                    logger.warning("anywhere: a certificate for %s this machine did not request is in the "
                                   "public logs: serial %s from %s", self.host, first["serial"], first["issuer"])
                    self._saved["unknown_certificate"] = first
                    self._write_state()
                    self._changed()
            elif found is not None and self._saved.pop("unknown_certificate", None) is not None:
                self._write_state()
                self._changed()
            await asyncio.sleep(cfg.ct_check_s)


class AnywhereFailed(Exception):
    """Access could not be turned on, or no phone could use a code now."""

    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def _running(task: asyncio.Task | None) -> bool:
    return task is not None and not task.done()


async def _cancel(task: asyncio.Task | None) -> None:
    if _running(task):
        task.cancel()
        try:
            await task
        except BaseException:
            pass


def _iso(epoch: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def _epoch(iso: str) -> float:
    from datetime import datetime
    return datetime.fromisoformat(iso).timestamp()
