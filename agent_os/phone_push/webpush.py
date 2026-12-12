# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Web push from the Mac (spec 211): message encryption (RFC 8291,
``aes128gcm`` from RFC 8188) and the Mac's own VAPID key (RFC 8292).

Built on ``cryptography``, which the app already ships (``pyjwt[crypto]``), so
no new package and nothing new for PyInstaller to find. The push service
(Apple, Google, Mozilla) only sees ciphertext; the phone decrypts with the
keys it handed the Mac when it subscribed.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import os
import struct
import time
from pathlib import Path
from urllib.parse import urlsplit

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

#: The record size advertised in the header; one record carries the whole
#: message (push services cap payloads at 4 KB anyway).
RECORD_SIZE = 4096
#: RFC 8292 asks for an ``exp`` no further than 24 hours out.
VAPID_LIFETIME = 12 * 3600
#: Apple refuses a VAPID token without a contact ``sub``.
VAPID_SUBJECT = "https://github.com/zqiren/Orbital"

#: Hosts a subscription endpoint may point at. Browsers only hand out
#: endpoints on their vendor's push service; anything else is refused, so a
#: paired phone cannot make the Mac POST to an arbitrary address.
PUSH_SERVICE_HOSTS = (
    "push.apple.com",                 # Safari / iOS Home Screen apps
    "fcm.googleapis.com",             # Chrome, Edge on Android
    "push.services.mozilla.com",      # Firefox
    "notify.windows.com",             # Edge on Windows
)


def b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64u_decode(text: str) -> bytes:
    text = (text or "").strip()
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _hmac(key: bytes, data: bytes) -> bytes:
    return hmac.new(key, data, hashlib.sha256).digest()


def _public_bytes(key) -> bytes:
    return key.public_key().public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)


def _derive(ecdh_secret: bytes, auth_secret: bytes, ua_public: bytes,
            as_public: bytes, salt: bytes) -> tuple[bytes, bytes]:
    """RFC 8291 §3.4: the content key and nonce."""
    prk_key = _hmac(auth_secret, ecdh_secret)
    key_info = b"WebPush: info\x00" + ua_public + as_public
    ikm = _hmac(prk_key, key_info + b"\x01")
    prk = _hmac(salt, ikm)
    cek = _hmac(prk, b"Content-Encoding: aes128gcm\x00\x01")[:16]
    nonce = _hmac(prk, b"Content-Encoding: nonce\x00\x01")[:12]
    return cek, nonce


def encrypt(plaintext: bytes, ua_public: bytes, auth_secret: bytes, *,
            salt: bytes | None = None, as_private=None) -> bytes:
    """The ``aes128gcm`` body for one push message to the phone whose
    ``p256dh`` key is ``ua_public`` and ``auth`` secret is ``auth_secret``.
    ``salt`` and ``as_private`` are fixed only by tests (the RFC vector)."""
    if len(plaintext) > RECORD_SIZE - 17 - 86:
        raise ValueError("push message too large")
    salt = salt if salt is not None else os.urandom(16)
    as_private = as_private if as_private is not None else ec.generate_private_key(ec.SECP256R1())
    as_public = _public_bytes(as_private)
    ua_key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), ua_public)
    ecdh_secret = as_private.exchange(ec.ECDH(), ua_key)
    cek, nonce = _derive(ecdh_secret, auth_secret, ua_public, as_public, salt)
    # One record, so it is the last: delimiter 0x02, no padding.
    ciphertext = AESGCM(cek).encrypt(nonce, plaintext + b"\x02", None)
    header = salt + struct.pack(">IB", RECORD_SIZE, len(as_public)) + as_public
    return header + ciphertext


def decrypt(body: bytes, ua_private, auth_secret: bytes) -> bytes:
    """What the phone does with a body from :func:`encrypt` (tests and the
    local push sink use it; the daemon never decrypts)."""
    salt = body[:16]
    (_rs, idlen) = struct.unpack(">IB", body[16:21])
    as_public = body[21:21 + idlen]
    ciphertext = body[21 + idlen:]
    as_key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), as_public)
    ecdh_secret = ua_private.exchange(ec.ECDH(), as_key)
    cek, nonce = _derive(ecdh_secret, auth_secret, _public_bytes(ua_private), as_public, salt)
    padded = AESGCM(cek).decrypt(nonce, ciphertext, None)
    end = padded.rstrip(b"\x00")
    if not end.endswith(b"\x02"):
        raise ValueError("not a final record")
    return end[:-1]


def endpoint_allowed(url: str, *, allow_loopback_http: bool = False) -> bool:
    """A subscription endpoint on a vendor's push service over https.
    ``allow_loopback_http`` lets a local test sink in (tests, the smoke)."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    if not host:
        return False
    if parts.scheme == "https":
        return any(host == h or host.endswith("." + h) for h in PUSH_SERVICE_HOSTS)
    if parts.scheme == "http" and allow_loopback_http:
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return host == "localhost"
    return False


class VapidKey:
    """The Mac's VAPID key pair: made on first use, kept in the data folder
    (owner-only file), never leaves the Mac. The phone subscribes with the
    public half; push services check each send against it."""

    def __init__(self, private_key):
        self._key = private_key
        self.public_key_b64u = b64u(_public_bytes(private_key))

    @classmethod
    def load_or_create(cls, path) -> "VapidKey":
        path = Path(path)
        try:
            key = serialization.load_pem_private_key(path.read_bytes(), password=None)
            if isinstance(key, ec.EllipticCurvePrivateKey):
                return cls(key)
        except FileNotFoundError:
            pass
        except (ValueError, TypeError, OSError):
            # Unreadable: keep it aside and make a new one. Phones then
            # subscribe again from their next open.
            try:
                path.rename(path.with_name(f"{path.name}.unreadable-{int(time.time())}"))
            except OSError:
                pass
        key = ec.generate_private_key(ec.SECP256R1())
        pem = key.private_bytes(serialization.Encoding.PEM,
                                serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption())
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(pem)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        return cls(key)

    def authorization(self, endpoint: str, *, now: float | None = None) -> str:
        """The ``Authorization`` header for a send to ``endpoint``."""
        parts = urlsplit(endpoint)
        aud = f"{parts.scheme}://{parts.netloc}"
        now = int(now if now is not None else time.time())
        head = b64u(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode())
        claims = b64u(json.dumps({"aud": aud, "exp": now + VAPID_LIFETIME, "sub": VAPID_SUBJECT},
                                 separators=(",", ":")).encode())
        signing_input = f"{head}.{claims}".encode()
        r, s = decode_dss_signature(self._key.sign(signing_input, ec.ECDSA(hashes.SHA256())))
        sig = b64u(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
        return f"vapid t={head}.{claims}.{sig}, k={self.public_key_b64u}"
