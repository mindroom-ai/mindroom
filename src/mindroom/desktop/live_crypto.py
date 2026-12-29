"""Ephemeral command encryption for two Python endpoints authenticated separately over pinned Olm."""

from __future__ import annotations

import base64
import hashlib
import json
import threading

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

__all__ = ["LiveCipher", "LiveHandshake"]

_PROTOCOL = b"mindroom.desktop.live.v1"
_MAX_PACKET = 12_000  # Base64 characters inside a single reliable LiveKit event.
_MAX_PLAINTEXT = _MAX_PACKET // 4 * 3 - 16  # AES-GCM tag.
_INVALID = "Invalid live desktop session or packet."


def _decode(value: str, limit: int) -> bytes:
    if not isinstance(value, str) or not 0 < len(value) <= limit:
        raise ValueError(_INVALID)
    raw = base64.b64decode(value, validate=True)
    if base64.b64encode(raw).decode("ascii") != value:
        raise ValueError(_INVALID)
    return raw


def _peer_key(value: str, local: bytes) -> bytes:
    raw = _decode(value, 44)
    # Accept only the canonical field element our peer emits, not X25519 aliases of our own key.
    if raw == local or int.from_bytes(raw, "little") >= 2**255 - 19:
        raise ValueError(_INVALID)
    return raw


def _canonical(value: dict[str, object]) -> bytes:
    if not isinstance(value, dict):
        raise TypeError(_INVALID)
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    # JSON would otherwise silently coerce e.g. integer keys into transcript strings.
    if len(data) > _MAX_PLAINTEXT or json.loads(data) != value:
        raise ValueError(_INVALID)
    return data


def _parse(data: bytes) -> dict[str, object]:
    message = json.loads(data.decode("utf-8"))
    if _canonical(message) != data:
        raise ValueError(_INVALID)
    return message


class LiveHandshake:
    """One ephemeral key pair per bootstrap, never reusable to reset a packet stream."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        try:
            private = X25519PrivateKey.generate()
            self._private: X25519PrivateKey | None = private
            self._public = private.public_key().public_bytes_raw()
        except Exception:
            raise ValueError(_INVALID) from None

    @property
    def public_key(self) -> str:
        """Return the only key material to send through the authenticated bootstrap."""
        return base64.b64encode(self._public).decode("ascii")

    def finish(self, peer_key: str, binding: dict[str, object], *, helper: bool) -> LiveCipher:
        """Bind the verified call context and both public keys in helper, agent order."""
        with self._lock:
            private, self._private = self._private, None
        if private is None or not binding or not isinstance(helper, bool):
            raise ValueError(_INVALID)
        try:
            peer = _peer_key(peer_key, self._public)
            shared = private.exchange(X25519PublicKey.from_public_bytes(peer))
            ordered = self._public + peer if helper else peer + self._public
            transcript = hashlib.sha256(ordered + _canonical(binding)).digest()
            keys = HKDF(algorithm=hashes.SHA256(), length=64, salt=transcript, info=_PROTOCOL).derive(shared)
            to_agent, to_helper = AESGCM(keys[:32]), AESGCM(keys[32:])
            return LiveCipher(to_agent, to_helper) if helper else LiveCipher(to_helper, to_agent)
        except Exception:
            raise ValueError(_INVALID) from None


class LiveCipher:
    """Independent implicit nonce streams require exact, reliable order in each direction."""

    def __init__(self, send: AESGCM, receive: AESGCM) -> None:
        self._lock = threading.RLock()
        self._send: AESGCM | None = send
        self._receive: AESGCM | None = receive
        self._sent = self._received = 0

    def close(self) -> None:
        """Drop both keys permanently, including on any packet failure."""
        with self._lock:
            self._send = self._receive = None

    def seal(self, message: dict[str, object]) -> str:
        """Serialize one small command or reply; never reuse a reserved nonce."""
        with self._lock:
            if self._send is None:
                raise ValueError(_INVALID)
            try:
                nonce = self._sent.to_bytes(12, "big")
                self._sent += 1
                packet = self._send.encrypt(nonce, _canonical(message), _PROTOCOL)
                return base64.b64encode(packet).decode("ascii")
            except Exception:
                self.close()
                raise ValueError(_INVALID) from None

    def open(self, packet: str) -> dict[str, object]:
        """Authenticate only the next packet before parsing or releasing any plaintext."""
        with self._lock:
            if self._receive is None:
                raise ValueError(_INVALID)
            try:
                nonce = self._received.to_bytes(12, "big")
                data = self._receive.decrypt(nonce, _decode(packet, _MAX_PACKET), _PROTOCOL)
                message = _parse(data)
                self._received += 1
            except Exception:
                self.close()
                raise ValueError(_INVALID) from None
            return message
