# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Settings -> Phone, "Reach this Mac from anywhere" (spec 211).

Turning the switch on: make (once) this machine's key pair and address, connect
to the relay, get a certificate for the address from a public certificate
authority (DNS-01, answered through the relay's DNS for this name only), then
serve the address: every phone connection the relay routes here ends TLS on
this machine. If the certificate cannot be had, the switch says it could not
be turned on; there is no readable fallback.

With no relay and phone domain configured (``AGENT_OS_PHONE_RELAY`` and
``AGENT_OS_PHONE_DOMAIN``, which the desktop shell sets from its built-in
values), the feature is absent: no switch, never an outbound connection.
The relay is contacted only while the switch is on.

Everything lives in ``<data dir>/phone_anywhere/``: ``machine_key.pem``
(the identity), ``acme_account.pem``, ``cert.pem`` + ``cert_key.pem`` (0600),
``state.json`` (switch position, the serials this machine requested, a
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

_sleep = asyncio.sleep      # the renew loop's sleep (tests run it on a fake clock)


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
    connect_timeout_s: float = 25.0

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
    def __init__(self, data_dir, asgi_app, config: AnywhereConfig | None, notify=None):
        self.config = config
        self.folder = Path(data_dir) / FOLDER
        self._notify = notify or (lambda snapshot: None)
        self.state = OFF
        self.reason: str | None = None if config else "not_configured"
        self.detail: str | None = None
        self.renew_error: str | None = None
        self.identity = None
        self.pipe: RelayPipe | None = None
        self.cert: dict | None = None
        self._saved = self._read_state()
        self._tasks: list[asyncio.Task] = []
        self._bring_up_task: asyncio.Task | None = None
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
        return bool(self._saved.get("enabled"))

    def _set_enabled(self, value: bool) -> None:
        if self.enabled != value:
            self._saved["enabled"] = value
            self._write_state()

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
            "relay_connected": bool(self.pipe and self.pipe.connected),
            "certificate": cert,
            "renew_error": self.renew_error,
            "unknown_certificate": self._saved.get("unknown_certificate"),
        }

    def _changed(self) -> None:
        try:
            self._notify(self.snapshot())
        except Exception:
            logger.debug("anywhere: change notification failed", exc_info=True)

    # -- lifecycle ----------------------------------------------------------

    async def startup(self) -> None:
        if self.available and self.enabled:
            self._bring_up_task = asyncio.ensure_future(self._bring_up(first=False))

    async def shutdown(self) -> None:
        await self._take_down()

    async def set_enabled(self, value: bool) -> dict:
        if not self.available:
            raise RuntimeError("not_configured")
        async with self._lock:
            if value:
                if self.state in (ON, TURNING_ON):
                    return self.snapshot()
                self._set_enabled(True)
                self.state, self.reason, self.detail = TURNING_ON, None, None
                self._bring_up_task = asyncio.ensure_future(self._bring_up(first=True))
            else:
                self._set_enabled(False)
                await self._take_down()
                self.state, self.reason, self.detail = OFF, None, None
                self._saved.pop("unknown_certificate", None)
                self._write_state()
        self._changed()
        return self.snapshot()

    async def _take_down(self) -> None:
        task, self._bring_up_task = self._bring_up_task, None
        current = asyncio.current_task()
        for t in [task, *self._tasks]:
            if t is not None and t is not current and not t.done():
                t.cancel()
                try:
                    await t
                except BaseException:
                    pass
        self._tasks = []
        self.endpoint.clear_certificate()
        self.endpoint.close_all()
        if self.pipe is not None:
            await self.pipe.stop()
            self.pipe = None

    def _fail(self, reason: str, detail: str) -> None:
        logger.warning("anywhere: could not turn on (%s): %s", reason, detail)
        self.state, self.reason, self.detail = FAILED, reason, detail[:500]
        self._set_enabled(False)

    async def _bring_up(self, first: bool) -> None:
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
            logger.info("anywhere: on at %s", self.address)
            self._tasks.append(asyncio.ensure_future(self._renew_loop()))
            if cfg.ct_url:
                self._tasks.append(asyncio.ensure_future(self._ct_loop()))
        except asyncio.CancelledError:
            raise
        except acme_mod.AcmeError as exc:
            await self._stop_pipe()
            self._fail(exc.reason, exc.detail)
        except _Unreachable as exc:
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
        if not await self.pipe.wait_connected(cfg.connect_timeout_s):
            reason = "relay_refused" if self.pipe.refused else "relay_unreachable"
            raise _Unreachable(reason, self.pipe.last_error or "no answer from the relay")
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


class _Unreachable(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def _iso(epoch: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def _epoch(iso: str) -> float:
    from datetime import datetime
    return datetime.fromisoformat(iso).timestamp()
