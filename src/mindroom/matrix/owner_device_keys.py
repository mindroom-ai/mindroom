"""Bounded import of owner-provided Megolm exports without logging their contents."""

from __future__ import annotations

import base64
import hashlib
import hmac
import sqlite3
from contextlib import closing
from typing import TypedDict

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from nio.crypto.key_export import FOOTER, HEADER
from nio.crypto.sessions import InboundGroupSession
from pydantic import TypeAdapter, ValidationError
from vodozemac import SessionKeyDecodeException

__all__ = ["MAX_KEY_FILE_BYTES", "read_megolm_export", "save_megolm_sessions"]

MAX_KEY_FILE_BYTES = 16 * 1024 * 1024
_MAX_EXPORT_ROUNDS = 10_000_000


class _ClaimedKeys(TypedDict):
    ed25519: str


class _SessionExport(TypedDict):
    algorithm: str
    session_key: str
    sender_claimed_keys: _ClaimedKeys
    sender_key: str
    room_id: str
    forwarding_curve25519_key_chain: list[str]


_EXPORT = TypeAdapter(list[_SessionExport])


def _decrypt_export(armor: str, passphrase: str) -> bytes:
    """Open the Matrix v1 export with the standard library's native PBKDF2 implementation."""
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
    """Read a standard Matrix export using nio without emitting nio's verbose import validation warnings."""
    if len(file_text.encode()) > MAX_KEY_FILE_BYTES:
        msg = "The Matrix key export exceeds 16 MiB."
        raise ValueError(msg)
    normalized = "".join(file_text.strip().splitlines())
    try:
        if not normalized.startswith(HEADER) or not normalized.endswith(FOOTER):
            raise ValueError  # noqa: TRY301 - collapse all invalid export errors into one safe message
        armor = normalized.removeprefix(HEADER).removesuffix(FOOTER)
        sessions = _EXPORT.validate_json(_decrypt_export(armor, passphrase), strict=True)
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


def save_megolm_sessions(
    database_path: str,
    user_id: str,
    device_id: str,
    pickle_key: str,
    sessions: list[InboundGroupSession],
) -> None:
    """Write one transaction in nio's ordinary SQLite schema, without rebinding its process-wide ORM models."""
    with closing(sqlite3.connect(database_path)) as database, database:
        database.execute("PRAGMA foreign_keys = ON")
        (account,) = database.execute(
            "SELECT id FROM accounts WHERE user_id = ? AND device_id = ?",
            (user_id, device_id),
        ).fetchone()
        database.executemany(
            "INSERT INTO megolminboundsessions (session_id, room_id, sender_key, fp_key, account_id, session) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(session_id) DO UPDATE SET session = excluded.session, "
            "fp_key = excluded.fp_key, sender_key = excluded.sender_key, room_id = excluded.room_id "
            "WHERE account_id = excluded.account_id",
            ((s.id, s.room_id, s.sender_key, s.ed25519, account, s.pickle(pickle_key)) for s in sessions),
        )
        database.executemany("DELETE FROM forwardedchains WHERE session_id = ?", ((s.id,) for s in sessions))
        database.executemany(
            "INSERT OR IGNORE INTO forwardedchains (sender_key, session_id) VALUES (?, ?)",
            ((key, s.id) for s in sessions for key in s.forwarding_chain),
        )
