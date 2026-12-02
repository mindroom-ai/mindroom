"""Compatibility upgrades for persisted script-run databases."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.turn_restrictions import from_legacy_hook_source

if TYPE_CHECKING:
    import sqlite3

    from mindroom.turn_restrictions import TurnRestrictions

_SCRIPT_RUN_COLUMN_MIGRATIONS = (
    ("turn_restrictions_json", "ALTER TABLE script_runs ADD COLUMN turn_restrictions_json TEXT"),
    # LEGACY_COMPAT: Script-run rows without a recovery signature column.
    # Legacy format: Script-run rows lacked recovery_signature.
    # Last legacy release: v2026.9.123; replacement: v2026.9.124 added recovery_signature for adopting a running worker.
    # Handling: Add the absent column in place; old rows read it as null, so a restart never adopts their workers.
    # Coverage: tests/test_script_run_store.py::test_run_store_migrates_existing_table_without_recovery_signature.
    ("recovery_signature", "ALTER TABLE script_runs ADD COLUMN recovery_signature TEXT"),
    # LEGACY_COMPAT: Script-run rows without a workflow run column.
    # Legacy format: Script-run rows lacked workflow_run_id.
    # Last legacy release: v2026.11.466; replacement: the next release adds workflow_run_id for workflow attempts.
    # Handling: Add the absent column in place; old rows read it as null, so they stay plain script runs.
    # Coverage: tests/test_script_run_store.py::test_run_store_migrates_existing_table_without_workflow_run_id.
    ("workflow_run_id", "ALTER TABLE script_runs ADD COLUMN workflow_run_id TEXT"),
    # LEGACY_COMPAT: Script-run rows without a script_check rule UID column.
    # Legacy format: Script-run rows lacked script_check_rule_uid.
    # Last legacy release: v2026.11.476; replacement: the next release adds script_check_rule_uid for script_check ticks.
    # Handling: Add the absent column in place; old rows read it as null, so they stay plain scripts or workflow runs.
    # Coverage: tests/test_script_check_triggers.py::test_script_runs_store_migrates_script_check_rule_uid.
    ("script_check_rule_uid", "ALTER TABLE script_runs ADD COLUMN script_check_rule_uid TEXT"),
    # LEGACY_COMPAT: Script-run rows without a runtime column.
    # Legacy format: A script_runs table from before the Monty tick runner.
    # Last legacy release: v2026.11.739 at this base; new rows have an explicit runtime.
    # Handling: Add the absent column with the original process runtime as its default.
    # Coverage: tests/test_script_check_execution.py::test_legacy_script_run_rows_default_to_process_runtime.
    ("runtime", "ALTER TABLE script_runs ADD COLUMN runtime TEXT NOT NULL DEFAULT 'process'"),
    # LEGACY_COMPAT: Script-run rows without resource snapshot columns.
    # Legacy format: Script-run rows lacked resource_profile, resource_requests_json, and resource_limits_json.
    # Last legacy release: v2026.8.96; replacement: v2026.8.97 added all three resource snapshot columns.
    # Handling: Add absent columns in place, preserving old rows and defaulting their resource snapshots to empty.
    # Coverage: tests/test_script_run_store.py::test_run_store_migrates_existing_table_for_resource_snapshots.
    ("resource_profile", "ALTER TABLE script_runs ADD COLUMN resource_profile TEXT"),
    (
        "resource_requests_json",
        "ALTER TABLE script_runs ADD COLUMN resource_requests_json TEXT NOT NULL DEFAULT '{}'",
    ),
    (
        "resource_limits_json",
        "ALTER TABLE script_runs ADD COLUMN resource_limits_json TEXT NOT NULL DEFAULT '{}'",
    ),
)
_SCRIPT_CALL_COLUMN_MIGRATIONS = (
    # LEGACY_COMPAT: Script-call rows without the effect stamp and result metadata columns.
    # Legacy format: Script-call rows lacked effect_started_at and metadata_json.
    # Last legacy release: v2026.11.476; replacement: the next release adds both columns for workflow tool nodes.
    # Handling: Add the absent columns in place; old rows read both as null, so an old unfinished call stays unproven.
    # Coverage: tests/test_script_run_store.py::test_run_store_migrates_existing_call_table_without_effect_columns.
    ("effect_started_at", "ALTER TABLE script_calls ADD COLUMN effect_started_at TEXT"),
    ("metadata_json", "ALTER TABLE script_calls ADD COLUMN metadata_json TEXT"),
)


def migrate_legacy_script_run_columns(connection: sqlite3.Connection) -> None:
    """Add columns absent from script-run databases created by older releases."""
    for table, migrations in (
        ("script_runs", _SCRIPT_RUN_COLUMN_MIGRATIONS),
        ("script_calls", _SCRIPT_CALL_COLUMN_MIGRATIONS),
    ):
        existing_columns = {str(row["name"]) for row in connection.execute(f"PRAGMA table_info({table})").fetchall()}
        for column_name, statement in migrations:
            if column_name not in existing_columns:
                connection.execute(statement)


# LEGACY_COMPAT: Script runs before durable turn restrictions.
# Legacy format: No turn_restrictions_json; watch runs may carry a hook_source string.
# Last legacy release: v2026.12.80 at this base; the next release writes turn_restrictions_json.
# Handling: Add a nullable column in place; when null, recover legacy denials without granting a scope.
# Coverage: tests/test_script_run_store.py::test_run_store_migrates_turn_restrictions.
def legacy_script_run_restrictions(row: sqlite3.Row) -> TurnRestrictions:
    """Recover the restrictions of a pre-upgrade script run."""
    source = row["hook_source"] if "hook_source" in row.keys() else None  # noqa: SIM118
    return from_legacy_hook_source(source if isinstance(source, str) else None).derived()
