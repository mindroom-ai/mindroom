"""Requester-plus-agent Desktop pairing over authenticated Matrix to-device events."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from mindroom.desktop.protocol import DesktopPairingMetadata, desktop_pairing_verification

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths

_PAIRING_TOKEN_BYTES = 24
_PAIRING_TTL_SECONDS = 15 * 60
_PAIRING_DB_NAME = "desktop_pairing.sqlite"


class DesktopPairingError(ValueError):
    """One pairing operation is invalid, expired, or unauthorized."""


@dataclass(frozen=True, slots=True)
class DesktopPairingStart:
    """New raw token returned only to the initiating requester."""

    token: str
    expires_at: int


@dataclass(frozen=True, slots=True)
class PendingDesktopPairing:
    """One pending pairing claim bound to a requester and exact agent."""

    requester_id: str
    agent_name: str
    expires_at: int
    device_user_id: str | None
    device_id: str | None
    device_ed25519: str | None
    initiator_device_id: str | None = None
    initiator_ed25519: str | None = None

    metadata: DesktopPairingMetadata = field(default_factory=DesktopPairingMetadata)
    rotate_pairing_ref: str | None = None

    @property
    def claimed(self) -> bool:
        """Return whether an authenticated local device has presented the token."""
        return all((self.device_user_id, self.device_id, self.device_ed25519))


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _pairing_db_path(runtime_paths: RuntimePaths) -> Path:
    return runtime_paths.storage_root / "tracking" / _PAIRING_DB_NAME


@contextmanager
def _pairing_connection(runtime_paths: RuntimePaths) -> Iterator[sqlite3.Connection]:
    path = _pairing_db_path(runtime_paths)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    connection = sqlite3.connect(path)
    try:
        path.chmod(0o600)
        # Serialize additive migrations as well as token claims and consumption.
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS desktop_pairings (
                token_hash TEXT PRIMARY KEY,
                requester_id TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                device_user_id TEXT,
                device_id TEXT,
                device_ed25519 TEXT,
                initiator_device_id TEXT,
                initiator_ed25519 TEXT,
                hostname TEXT,
                platform TEXT,
                label TEXT,
                rotate_pairing_ref TEXT
            )
            """,
        )
        existing_columns = {row[1] for row in connection.execute("PRAGMA table_info(desktop_pairings)").fetchall()}
        for column_name in (
            "initiator_device_id",
            "initiator_ed25519",
            "hostname",
            "platform",
            "label",
            "rotate_pairing_ref",
        ):
            if column_name not in existing_columns:
                connection.execute(f"ALTER TABLE desktop_pairings ADD COLUMN {column_name} TEXT")
        with connection:
            yield connection
    finally:
        connection.close()


def _purge_expired(connection: sqlite3.Connection, now: int) -> None:
    connection.execute("DELETE FROM desktop_pairings WHERE expires_at <= ?", (now,))


def create_desktop_pairing(
    runtime_paths: RuntimePaths,
    *,
    requester_id: str,
    agent_name: str,
    initiator_device_id: str | None = None,
    initiator_ed25519: str | None = None,
    rotate_pairing_ref: str | None = None,
    now: int | None = None,
) -> DesktopPairingStart:
    """Create one single-use pairing token bound to requester plus agent."""
    if (initiator_device_id is None) != (initiator_ed25519 is None):
        msg = "Initiator device ID and ed25519 key must both be provided or both omitted."
        raise DesktopPairingError(msg)
    current_time = int(time.time()) if now is None else now
    token = secrets.token_urlsafe(_PAIRING_TOKEN_BYTES)
    expires_at = current_time + _PAIRING_TTL_SECONDS
    with _pairing_connection(runtime_paths) as connection:
        _purge_expired(connection, current_time)
        connection.execute(
            """
            INSERT INTO desktop_pairings (
                token_hash, requester_id, agent_name, expires_at,
                initiator_device_id, initiator_ed25519, rotate_pairing_ref
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _token_hash(token),
                requester_id,
                agent_name,
                expires_at,
                initiator_device_id,
                initiator_ed25519,
                rotate_pairing_ref,
            ),
        )
    return DesktopPairingStart(token=token, expires_at=expires_at)


def _pending_pairing(
    row: tuple[
        str,
        str,
        int,
        str | None,
        str | None,
        str | None,
        str | None,
        str | None,
        str | None,
        str | None,
        str | None,
        str | None,
    ],
) -> PendingDesktopPairing:
    (
        requester_id,
        agent_name,
        expires_at,
        device_user_id,
        device_id,
        device_ed25519,
        initiator_device_id,
        initiator_ed25519,
        hostname,
        platform,
        label,
        rotate_pairing_ref,
    ) = row
    return PendingDesktopPairing(
        requester_id=requester_id,
        agent_name=agent_name,
        expires_at=expires_at,
        device_user_id=device_user_id,
        device_id=device_id,
        device_ed25519=device_ed25519,
        initiator_device_id=initiator_device_id,
        initiator_ed25519=initiator_ed25519,
        metadata=DesktopPairingMetadata(label=label, hostname=hostname, platform=platform),
        rotate_pairing_ref=rotate_pairing_ref,
    )


def _load_pairing(
    connection: sqlite3.Connection,
    token: str,
    *,
    now: int,
) -> PendingDesktopPairing:
    _purge_expired(connection, now)
    row = connection.execute(
        """
        SELECT requester_id, agent_name, expires_at,
               device_user_id, device_id, device_ed25519,
               initiator_device_id, initiator_ed25519, hostname, platform, label, rotate_pairing_ref
        FROM desktop_pairings WHERE token_hash = ?
        """,
        (_token_hash(token),),
    ).fetchone()
    if row is None:
        msg = "Desktop pairing code is invalid or expired."
        raise DesktopPairingError(msg)
    return _pending_pairing(row)


def claim_desktop_pairing(
    runtime_paths: RuntimePaths,
    *,
    token: str,
    agent_name: str,
    device_user_id: str,
    device_id: str,
    device_ed25519: str,
    allowed_requester_ids: tuple[str, ...] | None = None,
    metadata: DesktopPairingMetadata | None = None,
    now: int | None = None,
) -> PendingDesktopPairing:
    """Attach an authenticated device if the pending requester's pairing is still authorized."""
    current_time = int(time.time()) if now is None else now
    metadata = DesktopPairingMetadata.from_content(metadata.to_content()) if metadata else DesktopPairingMetadata()
    with _pairing_connection(runtime_paths) as connection:
        pending = _load_pairing(connection, token, now=current_time)
        if pending.agent_name != agent_name:
            msg = "Desktop pairing code belongs to another agent."
            raise DesktopPairingError(msg)
        if allowed_requester_ids is not None and pending.requester_id not in allowed_requester_ids:
            msg = "The requester is no longer eligible to pair with this agent."
            raise DesktopPairingError(msg)
        if pending.initiator_device_id is not None and device_user_id != pending.requester_id:
            msg = "Desktop pairing code does not belong to this Matrix account."
            raise DesktopPairingError(msg)
        claimed_identity = (pending.device_user_id, pending.device_id, pending.device_ed25519)
        new_identity = (device_user_id, device_id, device_ed25519)
        if pending.claimed and claimed_identity != new_identity:
            msg = "Desktop pairing code was already claimed by another device."
            raise DesktopPairingError(msg)
        saved = connection.execute(
            """
            UPDATE desktop_pairings
            SET device_user_id = ?, device_id = ?, device_ed25519 = ?,
                hostname = COALESCE(?, hostname), platform = COALESCE(?, platform), label = COALESCE(?, label)
            WHERE token_hash = ?
            RETURNING hostname, platform, label
            """,
            (*new_identity, metadata.hostname, metadata.platform, metadata.label, _token_hash(token)),
        ).fetchone()
        assert saved is not None
        hostname, platform, label = saved
        return replace(
            pending,
            device_user_id=device_user_id,
            device_id=device_id,
            device_ed25519=device_ed25519,
            metadata=DesktopPairingMetadata(hostname=hostname, platform=platform, label=label),
        )


@contextmanager
def confirm_desktop_pairing(
    runtime_paths: RuntimePaths,
    *,
    token: str,
    requester_id: str,
    agent_name: str,
    verification: str,
    initiator_device_id: str | None = None,
    initiator_ed25519: str | None = None,
    expected_device_id: str | None = None,
    expected_device_ed25519: str | None = None,
    now: int | None = None,
) -> Iterator[PendingDesktopPairing]:
    """Validate a claim and consume its token on successful exit, before roster publication."""
    current_time = int(time.time()) if now is None else now
    with _pairing_connection(runtime_paths) as connection:
        pending = _load_pairing(connection, token, now=current_time)
        if pending.requester_id != requester_id or pending.agent_name != agent_name:
            msg = "Desktop pairing code does not belong to this requester and agent."
            raise DesktopPairingError(msg)
        initiator = (pending.initiator_device_id, pending.initiator_ed25519)
        caller = (initiator_device_id, initiator_ed25519)
        if (any(initiator) or any(caller)) and (None in initiator or caller != initiator):
            msg = "Desktop pairing must be confirmed from the initiating device."
            raise DesktopPairingError(msg)
        if not pending.claimed:
            msg = "Desktop device has not claimed this pairing code yet."
            raise DesktopPairingError(msg)
        if expected_device_id is not None and pending.device_id != expected_device_id:
            msg = "Desktop pairing device ID does not match the claimed local device."
            raise DesktopPairingError(msg)
        if expected_device_ed25519 is not None and pending.device_ed25519 != expected_device_ed25519:
            msg = "Desktop pairing device key does not match the claimed local device."
            raise DesktopPairingError(msg)
        assert pending.device_ed25519 is not None
        expected_verification = desktop_pairing_verification(token, pending.device_ed25519)
        if not secrets.compare_digest(verification.upper().encode(), expected_verification.encode()):
            msg = "Desktop pairing verification does not match the claimed local device."
            raise DesktopPairingError(msg)
        yield pending
        connection.execute("DELETE FROM desktop_pairings WHERE token_hash = ?", (_token_hash(token),))


__all__ = [
    "DesktopPairingError",
    "DesktopPairingStart",
    "PendingDesktopPairing",
    "claim_desktop_pairing",
    "confirm_desktop_pairing",
    "create_desktop_pairing",
]
