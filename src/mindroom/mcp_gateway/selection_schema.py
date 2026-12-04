"""Selection storage with transaction-maintained gateway and requester byte charges."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sqlite3

# LEGACY_COMPAT: Gateway selections with agent names but no per-agent tool choices.
# Legacy format: JSON arrays in gateway_selections.agents, in a v3 OAuth database.
# Last legacy release: v2026.9.79; v2026.9.80 replaced arrays with tool selections by agent.
# Handling: Convert arrays to objects with null (all tools) values; update byte charges via the existing trigger.
# Coverage: tests/test_startup_convergence.py::test_storage_preparation_converts_released_v3_gateway_selections.
_LEGACY_SELECTION = "json_type(agents) = 'array'"


def has_legacy_selections(connection: sqlite3.Connection) -> bool:
    """Detect released arrays, including in stores already on the current OAuth schema version."""
    table_exists = connection.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'gateway_selections'",
    ).fetchone()
    return (
        table_exists is not None
        and connection.execute(
            f"SELECT 1 FROM gateway_selections WHERE {_LEGACY_SELECTION} LIMIT 1",  # noqa: S608
        ).fetchone()
        is not None
    )


def initialize_selections(connection: sqlite3.Connection) -> None:
    """Create durable owner settings and cascade account deletion through byte accounting."""
    connection.execute("""CREATE TABLE IF NOT EXISTS gateway_selections (
        owner_key TEXT PRIMARY KEY, requester_id TEXT NOT NULL,
        account_id TEXT REFERENCES gateway_accounts(account_id) ON DELETE CASCADE,
        agents TEXT NOT NULL,
        accounted_bytes INTEGER GENERATED ALWAYS AS (
            1024 + length(CAST(owner_key AS BLOB)) + 2 * length(CAST(requester_id AS BLOB))
            + COALESCE(length(CAST(account_id AS BLOB)), 0) + length(CAST(agents AS BLOB))
        ) STORED
    )""")
    connection.execute("CREATE INDEX IF NOT EXISTS selections_account ON gateway_selections(account_id)")
    for event, suffix, owner, delta in (
        ("INSERT", "insert", "NEW", "NEW.accounted_bytes"),
        ("UPDATE OF agents", "update", "NEW", "NEW.accounted_bytes - OLD.accounted_bytes"),
        ("DELETE", "delete", "OLD", "-OLD.accounted_bytes"),
    ):
        # Only closed schema constants are interpolated, never request data.
        connection.execute(f"""CREATE TRIGGER IF NOT EXISTS selections_usage_{suffix} AFTER {event} ON gateway_selections
            BEGIN
                UPDATE oauth_usage SET bytes_used = bytes_used + ({delta}) WHERE singleton = 1;
                INSERT INTO requester_usage (requester_id, bytes_used) VALUES ({owner}.requester_id, {delta})
                ON CONFLICT(requester_id) DO UPDATE SET bytes_used = bytes_used + excluded.bytes_used;
                DELETE FROM requester_usage WHERE requester_id = {owner}.requester_id AND bytes_used = 0;
            END""")  # noqa: S608
    # Preserve existing all-tools choices. The update trigger adjusts byte accounting.
    connection.execute(f"""UPDATE gateway_selections SET agents = (
        SELECT json_group_object(value, NULL) FROM json_each(gateway_selections.agents)
    ) WHERE {_LEGACY_SELECTION}""")  # noqa: S608
