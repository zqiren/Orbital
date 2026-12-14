# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""A small ACME client (RFC 8555) for this machine's own anywhere address.

Only what one certificate for one name needs: an account, an order, the
DNS-01 challenge (answered through the relay's DNS for this machine's own
name), finalize with a fresh key, download. ES256 throughout, built on
``cryptography`` and ``httpx`` (both already in the app), so no new package.

The certificate's private key never leaves this machine; the relay only ever
sees the TXT value, which is public by design.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Awaitable, Callable

import httpx
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.x509.oid import NameOID

from agent_os.relay.identity import write_private

logger = logging.getLogger(__name__)

LETS_ENCRYPT = "https://acme-v02.api.letsencrypt.org/directory"
ACCOUNT_KEY_FILE = "acme_account.pem"
_JOSE = "application/jose+json"


class AcmeError(Exception):
    """``reason``: ``ca_unreachable`` | ``rate_limited`` | ``certificate_refused``."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _int32(n: int) -> bytes:
    return n.to_bytes(32, "big")


def jwk_of(key: ec.EllipticCurvePrivateKey) -> dict:
    nums = key.public_key().public_numbers()
    return {"crv": "P-256", "kty": "EC", "x": b64url(_int32(nums.x)), "y": b64url(_int32(nums.y))}


def thumbprint(jwk: dict) -> str:
    canon = json.dumps(jwk, sort_keys=True, separators=(",", ":")).encode()
    return b64url(hashlib.sha256(canon).digest())


def dns01_txt(token: str, account_thumbprint: str) -> str:
    """The TXT value for a dns-01 challenge (RFC 8555 §8.4)."""
    key_auth = f"{token}.{account_thumbprint}".encode()
    return b64url(hashlib.sha256(key_auth).digest())


def new_cert_key_and_csr(host: str) -> tuple[bytes, bytes]:
    key = ec.generate_private_key(ec.SECP256R1())
    csr = (x509.CertificateSigningRequestBuilder()
           .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)]))
           .add_extension(x509.SubjectAlternativeName([x509.DNSName(host)]), critical=False)
           .sign(key, hashes.SHA256()))
    key_pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption())
    return key_pem, csr.public_bytes(serialization.Encoding.DER)


def load_or_create_account_key(folder) -> ec.EllipticCurvePrivateKey:
    path = Path(folder) / ACCOUNT_KEY_FILE
    try:
        key = serialization.load_pem_private_key(path.read_bytes(), password=None)
        if isinstance(key, ec.EllipticCurvePrivateKey):
            return key
    except FileNotFoundError:
        pass
    key = ec.generate_private_key(ec.SECP256R1())
    Path(folder).mkdir(parents=True, exist_ok=True)
    write_private(path, key.private_bytes(serialization.Encoding.PEM,
                                          serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    return key


SetTxt = Callable[[list[str]], Awaitable[None]]


class AcmeClient:
    def __init__(self, directory_url: str, account_key: ec.EllipticCurvePrivateKey,
                 verify: bool | str = True, timeout: float = 180.0):
        self.directory_url = directory_url
        self.key = account_key
        self.jwk = jwk_of(account_key)
        self.thumbprint = thumbprint(self.jwk)
        self.verify = verify
        self.timeout = timeout
        self._dir: dict = {}
        self._nonce: str | None = None
        self._kid: str | None = None
        self._http: httpx.AsyncClient | None = None

    # -- transport ----------------------------------------------------------

    def _sign(self, url: str, payload, use_kid: bool) -> dict:
        protected = {"alg": "ES256", "nonce": self._nonce, "url": url}
        if use_kid and self._kid:
            protected["kid"] = self._kid
        else:
            protected["jwk"] = self.jwk
        p64 = b64url(json.dumps(protected).encode())
        pl64 = "" if payload is None else b64url(json.dumps(payload).encode())
        der = self.key.sign(f"{p64}.{pl64}".encode(), ec.ECDSA(hashes.SHA256()))
        r, s = decode_dss_signature(der)
        return {"protected": p64, "payload": pl64, "signature": b64url(_int32(r) + _int32(s))}

    async def _fresh_nonce(self) -> None:
        resp = await self._request("HEAD", self._dir["newNonce"])
        self._nonce = resp.headers.get("Replay-Nonce")

    async def _request(self, method: str, url: str, **kw) -> httpx.Response:
        assert self._http is not None
        try:
            return await self._http.request(method, url, **kw)
        except httpx.HTTPError as exc:
            raise AcmeError("ca_unreachable", f"{type(exc).__name__}: {exc}") from exc

    async def _post(self, url: str, payload, use_kid: bool = True,
                    accept: str | None = None) -> httpx.Response:
        """POST a signed request (``payload`` None = POST-as-GET); retries a
        stale nonce, which a server may reject at any time."""
        for attempt in range(6):
            if not self._nonce:
                await self._fresh_nonce()
            headers = {"Content-Type": _JOSE}
            if accept:
                headers["Accept"] = accept
            resp = await self._request("POST", url, content=json.dumps(self._sign(url, payload, use_kid)),
                                       headers=headers)
            self._nonce = resp.headers.get("Replay-Nonce")
            if resp.status_code < 400:
                return resp
            problem = _problem(resp)
            if problem.get("type", "").endswith(":badNonce") and attempt < 5:
                continue
            raise _as_error(resp, problem)
        raise AcmeError("certificate_refused", "too many badNonce answers")

    # -- the flow -----------------------------------------------------------

    async def issue(self, host: str, set_txt: SetTxt) -> tuple[bytes, bytes]:
        """``(certificate chain PEM, private key PEM)`` for ``host``."""
        async with httpx.AsyncClient(verify=self.verify, timeout=30.0) as http:
            self._http = http
            try:
                return await asyncio.wait_for(self._issue(host, set_txt), self.timeout)
            except asyncio.TimeoutError:
                raise AcmeError("certificate_refused", "the certificate authority did not finish in time")
            finally:
                self._http = None
                try:
                    await set_txt([])
                except Exception:
                    logger.debug("acme: clearing the TXT value failed", exc_info=True)

    async def _issue(self, host: str, set_txt: SetTxt) -> tuple[bytes, bytes]:
        resp = await self._request("GET", self.directory_url)
        if resp.status_code != 200:
            raise AcmeError("ca_unreachable", f"directory answered {resp.status_code}")
        self._dir = resp.json()
        acct = await self._post(self._dir["newAccount"], {"termsOfServiceAgreed": True}, use_kid=False)
        self._kid = acct.headers["Location"]
        order_resp = await self._post(self._dir["newOrder"],
                                      {"identifiers": [{"type": "dns", "value": host}]})
        order_url = order_resp.headers["Location"]
        order = order_resp.json()
        for authz_url in order.get("authorizations", []):
            await self._authorize(authz_url, set_txt)
        key_pem, csr_der = new_cert_key_and_csr(host)
        order = await self._poll(order_url, ("ready", "valid"), ("invalid",))
        if order.get("status") == "ready":
            await self._post(order["finalize"], {"csr": b64url(csr_der)})
            order = await self._poll(order_url, ("valid",), ("invalid",))
        cert = await self._post(order["certificate"], None, accept="application/pem-certificate-chain")
        chain = cert.content
        if b"BEGIN CERTIFICATE" not in chain:
            raise AcmeError("certificate_refused", "the certificate download was not PEM")
        return chain, key_pem

    async def _authorize(self, authz_url: str, set_txt: SetTxt) -> None:
        authz = (await self._post(authz_url, None)).json()
        if authz.get("status") == "valid":
            return
        challenge = next((c for c in authz.get("challenges", []) if c.get("type") == "dns-01"), None)
        if challenge is None:
            raise AcmeError("certificate_refused", "no dns-01 challenge offered")
        await set_txt([dns01_txt(challenge["token"], self.thumbprint)])
        await self._post(challenge["url"], {})
        await self._poll(authz_url, ("valid",), ("invalid", "deactivated", "expired", "revoked"))

    async def _poll(self, url: str, done: tuple, failed: tuple) -> dict:
        while True:
            resp = await self._post(url, None)
            body = resp.json()
            status = body.get("status")
            if status in done:
                return body
            if status in failed:
                detail = _first_error(body)
                reason = "rate_limited" if "rateLimited" in detail else "certificate_refused"
                raise AcmeError(reason, f"{status}: {detail}"[:500])
            try:
                wait = float(resp.headers.get("Retry-After", "1"))
            except ValueError:
                wait = 1.0
            await asyncio.sleep(min(max(wait, 0.5), 10.0))


def _problem(resp: httpx.Response) -> dict:
    try:
        body = resp.json()
        return body if isinstance(body, dict) else {}
    except ValueError:
        return {}


def _as_error(resp: httpx.Response, problem: dict) -> AcmeError:
    kind = problem.get("type", "")
    detail = f"{resp.status_code} {kind} {problem.get('detail', '')}".strip()[:500]
    if kind.endswith(":rateLimited") or resp.status_code == 429:
        return AcmeError("rate_limited", detail)
    if resp.status_code >= 500:
        return AcmeError("ca_unreachable", detail)
    return AcmeError("certificate_refused", detail)


def _first_error(body: dict) -> str:
    err = body.get("error")
    if isinstance(err, dict):
        return f"{err.get('type', '')} {err.get('detail', '')}"
    for ch in body.get("challenges", []) or []:
        if isinstance(ch, dict) and isinstance(ch.get("error"), dict):
            return f"{ch['error'].get('type', '')} {ch['error'].get('detail', '')}"
    return ""


def certificate_info(chain_pem: bytes) -> dict:
    """``serial`` (lower-case hex), ``sha256``, ``not_before``, ``not_after``
    (ISO 8601 UTC) of the leaf certificate."""
    leaf = x509.load_pem_x509_certificates(chain_pem)[0]
    return {
        "serial": format(leaf.serial_number, "x"),
        "sha256": leaf.fingerprint(hashes.SHA256()).hex(),
        "not_before": leaf.not_valid_before_utc.isoformat(),
        "not_after": leaf.not_valid_after_utc.isoformat(),
        "issuer": leaf.issuer.rfc4514_string(),
    }


def renew_after(not_before_iso: str, not_after_iso: str) -> float:
    """Epoch seconds after which to renew: when a third of the lifetime is
    left (Let's Encrypt's advice; 30 days of a 90-day certificate)."""
    from datetime import datetime
    nb = datetime.fromisoformat(not_before_iso).timestamp()
    na = datetime.fromisoformat(not_after_iso).timestamp()
    return na - (na - nb) / 3.0


def now() -> float:
    return time.time()
