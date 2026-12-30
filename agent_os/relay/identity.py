# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""This machine's identity for the anywhere address (spec 211).

A key pair made on this machine the first time a phone is connected and kept
in the data folder. The address id is derived from the public key, so the relay needs no
registration: the machine signs a fresh challenge each time it connects and
the relay works out the id itself. Nobody without this key can be connected
under this address (the old relay's takeover cannot happen).

The derivation must match the relay's ``address.ts`` byte for byte (shared
test vector: seed bytes 0..31 -> ``srouskzyefomx67xd64s7je7cm``).
"""

from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

KEY_FILE = "machine_key.pem"
_DOMAIN_TAG = b"orbital-address-v1\0"


def address_id(raw_public_key: bytes) -> str:
    """26 lower-case base32 characters: sha256(tag + key), first 16 bytes."""
    if len(raw_public_key) != 32:
        raise ValueError("an Ed25519 public key is 32 bytes")
    digest = hashlib.sha256(_DOMAIN_TAG + raw_public_key).digest()[:16]
    return base64.b32encode(digest).decode("ascii").rstrip("=").lower()


def challenge_message(relay_host: str, nonce: str) -> bytes:
    return f"orbital-relay-v1\n{relay_host}\n{nonce}".encode("utf-8")


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


class MachineIdentity:
    def __init__(self, private_key: ed25519.Ed25519PrivateKey):
        self._key = private_key
        self.public_raw = private_key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        self.id = address_id(self.public_raw)

    @property
    def public_b64(self) -> str:
        return _b64url(self.public_raw)

    def host(self, zone: str) -> str:
        return f"{self.id}.{zone}"

    def sign(self, message: bytes) -> bytes:
        """Raw signature over ``message``; the caller's message starts with
        its own domain line, so a signature never fits another purpose."""
        return self._key.sign(message)

    def sign_challenge(self, relay_host: str, nonce: str) -> str:
        return _b64url(self._key.sign(challenge_message(relay_host, nonce)))

    @classmethod
    def from_seed(cls, seed: bytes) -> "MachineIdentity":
        return cls(ed25519.Ed25519PrivateKey.from_private_bytes(seed))


def load(folder) -> MachineIdentity | None:
    """The identity in ``folder``, or None when there is none yet."""
    path = Path(folder) / KEY_FILE
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    key = serialization.load_pem_private_key(data, password=None)
    if not isinstance(key, ed25519.Ed25519PrivateKey):
        raise ValueError(f"{path} is not an Ed25519 key")
    return MachineIdentity(key)


def load_or_create(folder) -> MachineIdentity:
    """The identity in ``folder``, made on first use (file mode 0600)."""
    found = load(folder)
    if found is not None:
        return found
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    key = ed25519.Ed25519PrivateKey.generate()
    write_private(folder / KEY_FILE, key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    return MachineIdentity(key)


def write_private(path: Path, data: bytes) -> None:
    """Write a secret file readable only by this user, atomically."""
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
