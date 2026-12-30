"""The journal's schema upgrades, in the order every backend runs them.

Each backend opens one schema transaction, in which every upgrade below runs
against what the database holds, then the current schema is created, and then the
conversions that fill it from tables an earlier release left run. An upgrade
inspects the tables and columns it converts and does nothing once they are
current, so a fresh or already-upgraded journal skips it. A new upgrade is one more
entry here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from .legacy_approval_failures import upgrade_failure_kind
from .legacy_approval_records import upgrade_approval_records
from .legacy_response_attempts import upgrade_continuation_identity
from .legacy_schema import (
    upgrade_hydration_recovery_revision,
    upgrade_hydration_walk_version,
    upgrade_legacy_journal,
    upgrade_outbox_reply_rows,
    upgrade_outbox_response_intent,
)
from .legacy_turn_rows import drop_replaced_indexes, upgrade_turn_records_to_rows
from .schema import UNRESOLVED_EDITS_TABLE, create_statement, schema_statements
from .tool_jobs import upgrade_tool_jobs_metadata

if TYPE_CHECKING:
    from collections.abc import Callable

    from .backend import Transaction
    from .schema import SchemaDialect

__all__ = ["SchemaInspector", "upgrade_schema"]


class SchemaInspector(Protocol):
    """What one backend's schema transaction currently holds."""

    @property
    def dialect(self) -> SchemaDialect:
        """Return the spellings of this backend."""
        ...

    def tables(self) -> frozenset[str]:
        """Return the names of every table."""
        ...

    def columns(self, table: str) -> frozenset[str]:
        """Return the column names of one table, empty when it does not exist."""
        ...


# LEGACY_COMPAT: turns written without a media provenance column.
# Legacy format: turn rows from before this feature have no durable proof that their prompts are text-only.
# Last legacy release: all releases before reaction reruns; the replacement adds nullable has_media.
# Handling: preserve existing rows as unknown; reaction reruns require explicit text-only provenance.
# Coverage: tests/test_turn_rerun.py::test_rerun_refuses_targets_or_requests_that_cannot_be_replayed


def _upgrade_turn_media_provenance(transaction: Transaction, inspector: SchemaInspector) -> None:
    columns = inspector.columns("turns")
    if columns and "has_media" not in columns:
        transaction.execute("ALTER TABLE turns ADD COLUMN has_media BOOLEAN")


# LEGACY_COMPAT: turn sources written without a disposition column.
# Legacy format: turn_sources rows from before goal mode record no classified disposition.
# Last legacy release: all releases before goal mode; the replacement adds nullable disposition.
# Handling: keep existing sources unclassified; do not infer an option from their stored prompt.
# Coverage: tests/test_turn_rows_conversion.py::test_every_oracle_legacy_input_converts_to_its_recorded_observables
# (legacy records remain unclassified; the column addition is not exercised directly.)


def _upgrade_source_disposition(transaction: Transaction, inspector: SchemaInspector) -> None:
    columns = inspector.columns("turn_sources")
    if columns and "disposition" not in columns:
        transaction.execute("ALTER TABLE turn_sources ADD COLUMN disposition TEXT")


# LEGACY_COMPAT: projected messages and held edits without a wire event type.
# Legacy format: before native polls, projection stored only m.room.message bodies and did not record their type.
# Last legacy release: v2026.12.391 at the native polls branch point; native polls record their exact wire type.
# Handling: default old rows to m.room.message; rebuild held edits to include the event type in their primary key.
# Coverage: tests/polls/test_poll_projection_upgrade.py::test_upgrade_backfills_projected_event_types.
def _upgrade_projected_event_type(transaction: Transaction, inspector: SchemaInspector) -> None:
    visible = inspector.columns("visible_messages")
    if visible and "event_type" not in visible:
        transaction.execute("ALTER TABLE visible_messages ADD COLUMN event_type TEXT NOT NULL DEFAULT 'm.room.message'")
    held = inspector.columns("unresolved_edits")
    if not held or "event_type" in held:
        return
    ddl = create_statement(UNRESOLVED_EDITS_TABLE, inspector.dialect)
    transaction.execute(ddl.replace("unresolved_edits", "unresolved_edits_with_type", 1))
    transaction.execute("""
        INSERT INTO unresolved_edits_with_type (
            principal_id, room_id, target_event_id, sender, edit_event_id, edit_ts, content_json
        ) SELECT principal_id, room_id, target_event_id, sender, edit_event_id, edit_ts, content_json
        FROM unresolved_edits
        """)
    transaction.execute("DROP TABLE unresolved_edits")
    transaction.execute("ALTER TABLE unresolved_edits_with_type RENAME TO unresolved_edits")


# LEGACY_COMPAT: room tenures written without a history import counter.
# Legacy format: room_membership had no history_generation column.
# Last legacy release: v2026.12.655, before room history sharing.
# Handling: add the column in place; existing rooms have not consumed any imports.
# Coverage: tests/test_journal_upgrade_boundary.py::test_upgrade_adds_room_history_generation.
def _upgrade_history_generation(transaction: Transaction, inspector: SchemaInspector) -> None:
    columns = inspector.columns("room_membership")
    if columns and "history_generation" not in columns:
        transaction.execute("ALTER TABLE room_membership ADD COLUMN history_generation BIGINT NOT NULL DEFAULT 0")


# LEGACY_COMPAT: persistent goals written before requester-only waits.
# Legacy format: conversation_goals stored event waits and pauses without a receipt boundary.
# Last legacy release: v2026.12.671 (branch point 64f105fb667765a09734280b920ef33742db17bd).
# The replacement is unreleased; recovery checks for the column, not a release tag.
# Handling: add nullable receipt and reply-sequence boundaries; do not reclassify existing waits or alter paused goals.
# Coverage: tests/test_journal_upgrade_boundary.py::test_upgrade_preserves_legacy_goal_states.
def _upgrade_goal_wait_receipt(transaction: Transaction, inspector: SchemaInspector) -> None:
    columns = inspector.columns("conversation_goals")
    if columns and "requester_wait_after_receipt" not in columns:
        transaction.execute("ALTER TABLE conversation_goals ADD COLUMN requester_wait_after_receipt BIGINT")
    if columns and "requester_wait_reply_sequence" not in columns:
        transaction.execute("ALTER TABLE conversation_goals ADD COLUMN requester_wait_reply_sequence BIGINT")


# LEGACY_COMPAT: pre-obligation journal sources have no trusted work attribution.
# Legacy format: journal_events without work_key and response_role.
# Last legacy release: v2026.12.788 at the design base; schema-based recovery.
# Handling: add nullable metadata without inventing historical producers or outcomes.
# Coverage: tests/test_journal_upgrade_boundary.py::test_upgrade_adds_response_obligation_metadata.
def _upgrade_response_obligations(transaction: Transaction, inspector: SchemaInspector) -> None:
    columns = inspector.columns("journal_events")
    for column in ("work_key", "response_role"):
        if columns and column not in columns:
            transaction.execute(f"ALTER TABLE journal_events ADD COLUMN {column} TEXT")


type _JournalUpgrade = Callable[[Transaction, SchemaInspector], None]

_JOURNAL_UPGRADES: tuple[_JournalUpgrade, ...] = (
    upgrade_legacy_journal,
    # Legacy approval cancellation settles sources with the current journal writer.
    _upgrade_response_obligations,
    upgrade_hydration_recovery_revision,
    upgrade_hydration_walk_version,
    upgrade_outbox_reply_rows,
    upgrade_outbox_response_intent,
    upgrade_continuation_identity,
    upgrade_failure_kind,
    upgrade_approval_records,
    drop_replaced_indexes,
    upgrade_tool_jobs_metadata,
    _upgrade_turn_media_provenance,
    _upgrade_source_disposition,
    _upgrade_projected_event_type,
    _upgrade_history_generation,
    _upgrade_goal_wait_receipt,
)


def upgrade_schema(transaction: Transaction, inspector: SchemaInspector) -> None:
    """Run every journal upgrade in order, create the current schema, and fill it from the tables they kept."""
    for upgrade in _JOURNAL_UPGRADES:
        upgrade(transaction, inspector)
    for statement in schema_statements(inspector.dialect):
        transaction.execute(statement)
    # A redaction's effects read membership, reply, and continuation tables that only the current schema has.
    upgrade_turn_records_to_rows(transaction, inspector)
