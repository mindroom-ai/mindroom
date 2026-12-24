"""Migrations for legacy journal layouts and approval records."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.logging_config import get_logger

from .schema import OUTBOX_PAYLOAD_OR_INTENT_CHECK, OUTBOX_TABLE, SQLITE_DIALECT

if TYPE_CHECKING:
    from .backend import Transaction
    from .upgrades import SchemaInspector

__all__ = [
    "upgrade_hydration_recovery_revision",
    "upgrade_hydration_walk_version",
    "upgrade_legacy_journal",
    "upgrade_outbox_reply_rows",
    "upgrade_outbox_response_intent",
]

logger = get_logger(__name__)

# LEGACY_COMPAT: Application-owned journal ingestion before durable Matrix consumers.
# Legacy format: Application-owned journal ingestion without matrix_sync_consumers.
# Last legacy release: v2026.9.28; replacement: v2026.9.29 transferred ingestion ownership.
# Handling: Retire unfinished transport work while preserving history, terminal turns, and journal generation.
# Coverage: tests/test_journal_upgrade_boundary.py::test_released_journal_upgrades_and_preserves_new_work.

# Recreate execution state instead of translating obsolete ownership or payloads.
# Children precede parents so this also works with foreign keys enabled.
_RETIRED_TABLES = (
    "interactive_selections",
    "interactive_questions",
    "interactive_questions_pre_selection",
    "approval_continuation_sources",
    "approval_continuation_calls",
    "approval_continuations",
    "approval_cards",
    "approval_cards_legacy_delivery",
    "background_approval_calls",
    "matrix_delivery_outbox",
    "response_outbox",
    "response_outbox_legacy_delivery",
    "reported_departures",
    "room_membership",
    "conversation_hydration",
    "room_history_recovery",
)


def upgrade_legacy_journal(transaction: Transaction, inspector: SchemaInspector) -> None:
    """Retire old work inside the transaction that installs the current schema.

    Keep event identities, projected history, completed-turn tracking, and the
    journal generation already bound to this installation. Creating the new
    consumer table in this same transaction makes the upgrade crash-atomic and
    prevents another open from retiring work admitted after the cutover.
    """
    existing_tables = inspector.tables()
    if "journal_events" not in existing_tables or "matrix_sync_consumers" in existing_tables:
        return
    logger.warning(
        "event_journal_legacy_work_retiring",
        consequence="Unfinished pre-Nio-1 requests, deliveries, and approvals will not resume; history is preserved",
    )
    for table in _RETIRED_TABLES:
        if table in existing_tables:
            transaction.execute(f"DROP TABLE {table}")
    transaction.execute(
        "UPDATE journal_events SET state = 'settled', source_json = '', semantic_consumer = NULL "
        "WHERE state = 'pending'",
    )
    # Late keys may add historical context, but must never revive an old turn.
    transaction.execute("UPDATE journal_events SET kind = 'opaque_history' WHERE kind = 'decryption_failure'")
    # Nio begins its own membership epochs at zero. Old content remains history,
    # while empty membership/hydration tables require a fresh source baseline.
    transaction.execute("UPDATE journal_events SET membership_epoch = 0 WHERE membership_epoch != 0")
    transaction.execute("UPDATE visible_messages SET membership_epoch = 0 WHERE membership_epoch != 0")


# LEGACY_COMPAT: Hydration markers written before walks had versions.
# Legacy format: conversation_hydration without a walk_version column. Its thread markers came from a walk that trusted
# a recursive relations walk to return every edit, which Tuwunel's paging does not, so a streamed reply whose ending it
# missed sat at its placeholder under a marker that said the thread was whole.
# Last legacy release: v2026.10.564, the newest release before walk versions; replacement: the next release writes
# walk_version 1, whose thread walk looks up the edits of every message it left mid-stream.
# Handling: adds walk_version as 0 to every existing marker. Rooms and threads walk again on their next read.
# Coverage: tests/test_journal_upgrade_boundary.py::test_unversioned_hydration_markers_no_longer_stand,
# tests/test_conversation_hydration.py::TestMarkersFromAnOlderWalk.
def upgrade_hydration_walk_version(transaction: Transaction, inspector: SchemaInspector) -> None:
    """Version the hydration markers of a journal created before walk versions, inside the schema transaction."""
    hydration_columns = inspector.columns("conversation_hydration")
    if not hydration_columns or "walk_version" in hydration_columns:
        return
    transaction.execute("ALTER TABLE conversation_hydration ADD COLUMN walk_version BIGINT NOT NULL DEFAULT 0")


# LEGACY_COMPAT: Thread walks without a room recovery revision.
# Legacy format: conversation_hydration did not record which sync gap a thread walk followed.
# Last legacy release: v2026.12.629; replacement: thread walks record the outstanding recovery revision.
# Handling: NULL preserves healthy markers but cannot certify a thread across an outstanding gap.
# Coverage: tests/test_journal_upgrade_boundary.py::test_hydration_upgrade_preserves_markers_only_outside_a_gap.
def upgrade_hydration_recovery_revision(transaction: Transaction, inspector: SchemaInspector) -> None:
    """Leave existing markers without proof of a post-gap walk."""
    columns = inspector.columns("conversation_hydration")
    if columns and "recovery_revision" not in columns:
        transaction.execute("ALTER TABLE conversation_hydration ADD COLUMN recovery_revision BIGINT")


_PRE_REPLY_OUTBOX_COLUMNS = (
    "principal_id, delivery_id, stage, event_type, room_id, membership_epoch, thread_id, transaction_id, "
    "payload_json, result_json, edits_event_id, edit_target_pending, attempted, retired, "
    "permanent_failure_reason, sending_device_id, acknowledged_event_id, created_at_ns"
)


def _rebuild_sqlite_outbox(transaction: Transaction, columns: str) -> None:
    transaction.execute("ALTER TABLE matrix_delivery_outbox RENAME TO matrix_delivery_outbox_before_upgrade")
    transaction.execute(OUTBOX_TABLE)
    # Omitted columns, including response_intent_json, default to NULL.
    transaction.execute(
        f"INSERT INTO matrix_delivery_outbox ({columns}) "  # noqa: S608 - fixed column lists
        f"SELECT {columns} FROM matrix_delivery_outbox_before_upgrade",
    )
    # The indexes follow the renamed table; the schema recreates them after the upgrade.
    transaction.execute("DROP TABLE matrix_delivery_outbox_before_upgrade")


# LEGACY_COMPAT: Outbox rows without reply identity and with only initial and final stages.
# Legacy format: matrix_delivery_outbox without reply_id, span_id, reply_sequence, and reply_row_json columns, whose
# stage CHECK constraint admits only 'initial' and 'final'.
# Last legacy release: v2026.10.227; replacement: the durable reply messages of v2026.10.228 add the four nullable
# columns and the 'edit' stage for non-terminal reply writes.
# Handling: SQLite rebuilds the table under the new definition and copies every row unchanged, before the schema's
# indexes are created; PostgreSQL adds the columns and replaces the stage constraint. Existing rows keep null reply
# identity, which every reader treats as a delivery that is not a reply row.
# Coverage: tests/test_journal_upgrade_boundary.py::test_outbox_upgrade_keeps_rows_and_admits_edit_stage.
def upgrade_outbox_reply_rows(transaction: Transaction, inspector: SchemaInspector) -> None:
    """Admit reply rows in an outbox created before them, inside the schema transaction."""
    outbox_columns = inspector.columns("matrix_delivery_outbox")
    if not outbox_columns or "reply_id" in outbox_columns:
        return
    if inspector.dialect is SQLITE_DIALECT:
        _rebuild_sqlite_outbox(transaction, _PRE_REPLY_OUTBOX_COLUMNS)
        return
    transaction.execute("ALTER TABLE matrix_delivery_outbox ADD COLUMN IF NOT EXISTS reply_id TEXT")
    transaction.execute("ALTER TABLE matrix_delivery_outbox ADD COLUMN IF NOT EXISTS span_id TEXT")
    transaction.execute("ALTER TABLE matrix_delivery_outbox ADD COLUMN IF NOT EXISTS reply_sequence BIGINT")
    transaction.execute("ALTER TABLE matrix_delivery_outbox ADD COLUMN IF NOT EXISTS reply_row_json TEXT")
    # The released constraint is unnamed in its DDL; find it in the catalog
    # rather than trusting the name PostgreSQL generated for it.
    for row in transaction.fetchall(
        """
        SELECT conname FROM pg_constraint
        WHERE conrelid = 'matrix_delivery_outbox'::regclass AND contype = 'c'
          AND strpos(pg_get_constraintdef(oid), 'stage') > 0
        """,
    ):
        transaction.execute(f'ALTER TABLE matrix_delivery_outbox DROP CONSTRAINT "{row["conname"]}"')
    transaction.execute(
        "ALTER TABLE matrix_delivery_outbox ADD CONSTRAINT matrix_delivery_outbox_stage_check "
        "CHECK (stage IN ('initial', 'final', 'edit'))",
    )


# LEGACY_COMPAT: Outbox rows written before durable response intents.
# Legacy format: every row has a non-null payload_json and no response_intent_json column.
# Handling: make payload nullable and preserve existing frozen rows with a null intent.
# Coverage: tests/test_journal_upgrade_boundary.py::test_outbox_response_intent_upgrade


def upgrade_outbox_response_intent(transaction: Transaction, inspector: SchemaInspector) -> None:
    """Allow a response intent to become durable before its wire payload exists."""
    columns = inspector.columns("matrix_delivery_outbox")
    if not columns or "response_intent_json" in columns:
        return
    if inspector.dialect is SQLITE_DIALECT:
        _rebuild_sqlite_outbox(
            transaction,
            _PRE_REPLY_OUTBOX_COLUMNS + ", reply_id, span_id, reply_sequence, reply_row_json",
        )
        return
    transaction.execute("ALTER TABLE matrix_delivery_outbox ADD COLUMN IF NOT EXISTS response_intent_json TEXT")
    transaction.execute("ALTER TABLE matrix_delivery_outbox ALTER COLUMN payload_json DROP NOT NULL")
    transaction.execute(
        "ALTER TABLE matrix_delivery_outbox DROP CONSTRAINT IF EXISTS matrix_delivery_outbox_payload_or_intent_check",
    )
    transaction.execute(f"ALTER TABLE matrix_delivery_outbox ADD {OUTBOX_PAYLOAD_OR_INTENT_CHECK}")
