# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cards, invites, short codes and signed requests: the pure parts.

* **Card** ``{v, name, key, does?, url?}``: a person's machine key, name and
  their own line about what they do ("" = none, absent = not said). The
  address is always derived from the key. ``url`` is the development override
  and is read only by a daemon that itself runs with
  ``AGENT_OS_PEOPLE_BASE_URL``, so a card can never point a normal install at
  an address of its choosing.
* **Invite** ``orbital-invite:`` + base64url(JSON): a card, an invite id, its
  secret and its expiry. The joiner proves it holds the secret with an HMAC
  over both machines' ids; the secret itself never travels back.
* **Short code**: 8 characters. scrypt(code) gives the key the invite is
  sealed with and the name it is stored under, so whoever stores it can
  neither read it nor cheaply guess the code from its name.
* **Signature** over the recipient's address id, method, path, time and body
  hash, with the sender's machine key.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from agent_os.relay.identity import MachineIdentity, address_id
from agent_os.sources.framing import clean_line

INVITE_PREFIX = "orbital-invite:"
NAME_CAP = 60
DOES_CAP = 80
MAX_SKEW_S = 300

H_KEY = "x-orbital-peer-key"
H_TIME = "x-orbital-peer-time"
H_SIGNATURE = "x-orbital-peer-signature"
H_BODY = "x-orbital-peer-body"
H_INVITE = "x-orbital-peer-invite"

# No 0/O, 1/I/L: read aloud and typed by hand.
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
CODE_LENGTH = 8


class InviteError(ValueError):
    """``code``: ``invalid`` | ``expired``."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def unb64(text: str) -> bytes:
    return base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True)


def dev_base_url() -> str | None:
    """The development override: this daemon's own URL, set only by the
    environment (no route and no setting can turn it on)."""
    url = (os.environ.get("AGENT_OS_PEOPLE_BASE_URL") or "").strip().rstrip("/")
    return url or None


# ── cards ───────────────────────────────────────────────────────────────────


def clean_name(name) -> str:
    return clean_line(name if isinstance(name, str) else "", NAME_CAP)


def clean_does(text) -> str:
    """What a person says they do: one short plain line, mine or another's."""
    return clean_line(text[:1000] if isinstance(text, str) else "", DOES_CAP)


def make_card(name: str, public_raw: bytes, does: str = "") -> dict:
    card = {"v": 1, "name": clean_name(name), "key": b64(public_raw), "does": clean_does(does)}
    url = dev_base_url()
    if url:
        card["url"] = url
    return card


def read_card(raw) -> dict:
    """``{id, name, key, does, url}`` from a card, or InviteError("invalid").
    ``does`` is None when the card does not say."""
    try:
        key = unb64(raw["key"])
        ident = address_id(key)
        name = clean_name(raw.get("name"))
    except Exception:
        raise InviteError("invalid")
    if not name:
        name = ident[:8]
    url = raw.get("url") if dev_base_url() else None
    if not (isinstance(url, str) and url.startswith(("http://", "https://"))):
        url = None
    does = clean_does(raw["does"]) if isinstance(raw.get("does"), str) else None
    return {"id": ident, "name": name, "key": b64(key), "does": does, "url": url and url.rstrip("/")}


# ── invites ─────────────────────────────────────────────────────────────────


def encode_invite(card: dict, invite_id: str, secret: str, expires_at: float) -> str:
    raw = json.dumps({"v": 1, "card": card, "id": invite_id, "secret": secret,
                      "exp": int(expires_at)}, ensure_ascii=False, separators=(",", ":"))
    return INVITE_PREFIX + b64(raw.encode("utf-8"))


def decode_invite(line: str, *, now: float | None = None) -> dict:
    """``{card, id, secret, exp}``. The line may sit inside other pasted text."""
    text = line if isinstance(line, str) else ""
    at = text.find(INVITE_PREFIX)
    if at < 0 or len(text) > 20_000:
        raise InviteError("invalid")
    token = text[at + len(INVITE_PREFIX):].split()
    try:
        data = json.loads(unb64(token[0]))
        out = {"card": read_card(data["card"]), "id": str(data["id"]),
               "secret": str(data["secret"]), "exp": float(data["exp"])}
    except InviteError:
        raise
    except Exception:
        raise InviteError("invalid")
    if (time.time() if now is None else now) >= out["exp"]:
        raise InviteError("expired")
    return out


def invite_proof(secret: str, creator_id: str, joiner_id: str) -> str:
    msg = f"orbital-invite-v1\n{creator_id}\n{joiner_id}".encode()
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()


# ── short codes ─────────────────────────────────────────────────────────────


def new_code() -> str:
    raw = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
    return f"{raw[:4]}-{raw[4:]}"


def normalize_code(code) -> str:
    raw = "".join(c for c in str(code or "").upper() if c.isalnum())
    if len(raw) != CODE_LENGTH or any(c not in CODE_ALPHABET for c in raw):
        raise InviteError("invalid")
    return raw


def _code_keys(code: str) -> tuple[str, bytes]:
    """(the name it is stored under, the key it is sealed with)."""
    out = hashlib.scrypt(normalize_code(code).encode(), salt=b"orbital-people-code-v1",
                         n=2 ** 15, r=8, p=1, maxmem=64 * 1024 * 1024, dklen=64)
    return hashlib.sha256(out[:32]).hexdigest(), out[32:]


def seal_invite(code: str, line: str) -> tuple[str, str]:
    """(rendezvous name, sealed blob). Slow on purpose: call off the loop."""
    name, key = _code_keys(code)
    nonce = os.urandom(12)
    return name, b64(nonce + AESGCM(key).encrypt(nonce, line.encode(), name.encode()))


def rendezvous_name(code: str) -> str:
    return _code_keys(code)[0]


def open_invite(code: str, blob: str) -> str:
    name, key = _code_keys(code)
    try:
        raw = unb64(blob)
        return AESGCM(key).decrypt(raw[:12], raw[12:], name.encode()).decode()
    except (InvalidTag, ValueError):
        raise InviteError("invalid")


# ── signed requests ─────────────────────────────────────────────────────────


def _message(recipient_id: str, method: str, path: str, at: str, body_hash: str) -> bytes:
    return "\n".join(("orbital-peer-v1", recipient_id, method.upper(), path, at,
                      body_hash)).encode()


def sign_headers(identity: MachineIdentity, recipient_id: str, method: str, path: str,
                 body: bytes, *, now: float | None = None) -> dict[str, str]:
    at = str(int(time.time() if now is None else now))
    digest = hashlib.sha256(body).hexdigest()
    return {H_KEY: identity.public_b64, H_TIME: at, H_BODY: digest,
            H_SIGNATURE: b64(identity.sign(_message(recipient_id, method, path, at, digest)))}


@dataclass(frozen=True)
class Signed:
    id: str            # the sender's address id, derived from its key
    body_hash: str     # what the body must hash to (checked as it is read)
    signature: str
    invite: str | None


def verify_headers(headers, own_id: str, method: str, path: str,
                   *, now: float | None = None) -> Signed | None:
    """The sender of a signed request, or None (bad key, bad signature, stale
    time, meant for another machine). ``headers``: ASGI ``(name, value)`` byte
    pairs. The body is not read here; its declared hash is what was signed."""
    got = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in headers or []
           if k.lower().startswith(b"x-orbital-peer-")}
    try:
        key = unb64(got[H_KEY])
        ident = address_id(key)
        at = int(got[H_TIME])
        if abs((time.time() if now is None else now) - at) > MAX_SKEW_S:
            return None
        ed25519.Ed25519PublicKey.from_public_bytes(key).verify(
            unb64(got[H_SIGNATURE]),
            _message(own_id, method, path, got[H_TIME], got[H_BODY]))
    except (KeyError, ValueError, InvalidSignature):
        return None
    return Signed(ident, got[H_BODY], got[H_SIGNATURE], got.get(H_INVITE))


def is_signed(headers) -> bool:
    return any(k.lower() == H_KEY.encode() for k, _ in headers or [])
