"""Bounded import of owner-provided Megolm exports without logging their contents."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from jsonschema import ValidationError
from nio.crypto.key_export import FOOTER, HEADER
from nio.crypto.sessions import InboundGroupSession
from nio.schemas import Schemas, validate_json
from vodozemac import SessionKeyDecodeException

__all__ = ["MAX_KEY_FILE_BYTES", "read_megolm_export"]

MAX_KEY_FILE_BYTES = 15 * 1024 * 1024
_MAX_EXPORT_ROUNDS = 10_000_000


def _decrypt_export(armor: str, passphrase: str) -> bytes:
    """Use native PBKDF2 because nio's Python HMAC loop is too slow at Chat's default round count."""
    payload = base64.b64decode(armor + "=" * (-len(armor) % 4), validate=True)
    if len(payload) < 69 or payload[0] != 1:
        raise ValueError
    rounds = int.from_bytes(payload[33:37], "big")
    if not 0 < rounds <= _MAX_EXPORT_ROUNDS:
        raise ValueError
    key = hashlib.pbkdf2_hmac("sha512", passphrase.encode(), payload[1:17], rounds, dklen=64)
    if not hmac.compare_digest(hmac.digest(key[32:], payload[:-32], "sha256"), payload[-32:]):
        raise ValueError
    decryptor = Cipher(algorithms.AES(key[:32]), modes.CTR(payload[17:33])).decryptor()
    return decryptor.update(payload[37:-32]) + decryptor.finalize()


def read_megolm_export(file_text: str, passphrase: str) -> list[InboundGroupSession]:
    """Read and validate an export with nio without logging invalid session contents."""
    if len(file_text.encode()) > MAX_KEY_FILE_BYTES:
        msg = "The Matrix key export exceeds 15 MiB."
        raise ValueError(msg)
    normalized = "".join(file_text.strip().splitlines())
    try:
        if not normalized.startswith(HEADER) or not normalized.endswith(FOOTER):
            raise ValueError  # noqa: TRY301 - collapse invalid exports into one safe message
        armor = normalized.removeprefix(HEADER).removesuffix(FOOTER)
        sessions = json.loads(_decrypt_export(armor, passphrase))
        if isinstance(sessions, list):
            sessions = [
                item
                for item in sessions
                if not isinstance(item, dict)
                or (
                    isinstance(claimed := item.get("sender_claimed_keys"), dict)
                    and isinstance(claimed.get("ed25519"), str)
                )
            ]
        validate_json(sessions, Schemas.megolm_key_import)
    except (ValueError, ValidationError):
        msg = "Could not read the Matrix key export. Check the file and passphrase."
        raise ValueError(msg) from None
    imported = []
    for item in sessions:
        if item["algorithm"] != "m.megolm.v1.aes-sha2":
            continue
        try:
            session = InboundGroupSession.import_session(
                item["session_key"],
                item["sender_claimed_keys"]["ed25519"],
                item["sender_key"],
                item["room_id"],
                item["forwarding_curve25519_key_chain"],
            )
        except SessionKeyDecodeException:
            continue
        imported.append(session)
    return imported
