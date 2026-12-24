"""Bounded import of owner-provided Megolm exports without logging their contents."""

from __future__ import annotations

import base64
import json

from jsonschema import ValidationError
from nio.crypto.key_export import FOOTER, HEADER, decrypt
from nio.crypto.sessions import InboundGroupSession
from nio.schemas import Schemas, validate_json
from vodozemac import SessionKeyDecodeException

__all__ = ["MAX_KEY_FILE_BYTES", "read_megolm_export"]

MAX_KEY_FILE_BYTES = 2 * 1024 * 1024
_MAX_EXPORT_ROUNDS = 1_000_000


def read_megolm_export(file_text: str, passphrase: str) -> list[InboundGroupSession]:
    """Read a standard Matrix export using nio without emitting nio's verbose import validation warnings."""
    if len(file_text.encode()) > MAX_KEY_FILE_BYTES:
        msg = "The Matrix key export exceeds 2 MiB."
        raise ValueError(msg)
    normalized = file_text.strip().replace("\n", "")
    try:
        if not normalized.startswith(HEADER) or not normalized.endswith(FOOTER):
            raise ValueError  # noqa: TRY301 - collapse all invalid export errors into one safe message
        armor = normalized.removeprefix(HEADER).removesuffix(FOOTER)
        # Inspect only the format header; nio still authenticates and decrypts the original export.
        header = base64.b64decode(armor[:52], validate=True)
        if len(header) < 37 or not 0 < int.from_bytes(header[33:37], "big") <= _MAX_EXPORT_ROUNDS:
            raise ValueError  # noqa: TRY301 - collapse all invalid export errors into one safe message
        # Keep the upload in memory, leaving no import file behind even on process death.
        sessions = json.loads(decrypt(armor, passphrase))
        validate_json(sessions, Schemas.megolm_key_import)
        return [
            InboundGroupSession.import_session(
                item["session_key"],
                item["sender_claimed_keys"]["ed25519"],
                item["sender_key"],
                item["room_id"],
                item["forwarding_curve25519_key_chain"],
            )
            for item in sessions
            if item["algorithm"] == "m.megolm.v1.aes-sha2"
        ]
    except (ValueError, ValidationError, SessionKeyDecodeException):
        msg = "Could not read the Matrix key export. Check the file and passphrase."
        raise ValueError(msg) from None
