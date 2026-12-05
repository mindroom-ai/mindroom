"""Retire released pre-durable transport work without changing Matrix crypto keys."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

from nio import LocalProtocolError
from nio.crypto import OlmAccount
from nio.store._sqlite_lease import FileLease

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["retire_legacy_crypto_recovery"]

logger = get_logger(__name__)

_LEGACY_TRANSPORT_TABLES = ("pendingtimelineevents", "syncrecoverygaps", "syncrecoveryabandonedrooms", "synctokens")

# LEGACY_COMPAT: Crypto stores with retired transport recovery tables.
# Legacy format: Dependency-owned 0.40 crypto store with pre-durable transport recovery tables.
# Last legacy release: v2026.9.28; replacement: v2026.9.29 selected dependency 1.0 durable ingestion.
# Handling: Validate the retained account pickle, then retire pending recovery rows and legacy sync tokens in one
# transaction under the file lease while preserving identity, trust, and keys.
# Coverage: tests/test_legacy_crypto_upgrade.py::test_owned_startup_retires_legacy_recovery_without_changing_keys,
# tests/test_legacy_crypto_upgrade.py::test_legacy_sync_checkpoint_is_not_adopted,
# tests/test_legacy_crypto_upgrade.py::test_crypto_retirement_authenticates_the_configured_pickle_key.


def retire_legacy_crypto_recovery(
    database_path: Path,
    *,
    user_id: str,
    device_id: str,
    pickle_key: str = "DEFAULT_KEY",
) -> None:
    """Permit first durable adoption after explicitly abandoning old transport work.

    Nio 1.0 refuses outstanding 0.40 recovery but no longer exposes its old
    settlement API. Authenticate retained keys before retiring recovery and
    obsolete sync checkpoints in one transaction under Nio's exclusive file
    lease. Never reset an existing durable stream or edit crypto/trust records.
    """
    if not database_path.exists():
        return
    with closing(FileLease(database_path)), closing(sqlite3.connect(database_path, timeout=10)) as connection:
        connection.execute("PRAGMA synchronous = FULL")
        connection.execute("BEGIN IMMEDIATE")
        with connection:
            tables = {
                row[0].lower() for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            if tables & {"niodurablemeta", "nioingestmeta"}:
                return
            transport_tables = tuple(table for table in _LEGACY_TRANSPORT_TABLES if table in tables)
            accounts = (
                connection.execute("SELECT user_id, device_id, account, shared FROM accounts").fetchall()
                if "accounts" in tables
                else []
            )
            if not accounts:
                if any(
                    connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None  # noqa: S608
                    for table in transport_tables
                ):
                    msg = "Legacy Matrix store account is missing"
                    raise LocalProtocolError(msg)
                return
            if any(account[:2] != (user_id, device_id) for account in accounts):
                msg = "Legacy Matrix store account/device identity mismatch"
                raise LocalProtocolError(msg)
            for _, _, pickle, shared in accounts:
                OlmAccount.from_pickle(pickle, pickle_key, bool(shared))
            retired = 0
            for table in transport_tables:
                retired += connection.execute(f"DELETE FROM {table}").rowcount  # noqa: S608 - fixed legacy tables
        if retired:
            logger.warning("matrix_legacy_recovery_retired", row_count=retired)
