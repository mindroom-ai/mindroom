"""Read workflow usage written by a release without invocation-level attribution."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import sqlite3

__all__ = ["count_unowned_usage", "legacy_invocation_usage"]

# The usage table is append-only while the run and its descendants are kept. Count
# the unowned rows at admission rather than relying on rowid or the reported attempt:
# SQLite can renumber rowids, and collecting a cut-short turn can write to an older attempt.
_SUBTREE = (
    "WITH RECURSIVE runs(id, attached) AS (SELECT run_id, 1 FROM workflow_runs WHERE run_id = ? "
    "UNION ALL SELECT run_id, attached AND substr(owner, 1, 7) = 'nested:' "
    "AND (origin_job_id IS NULL OR origin_job_id = owner) AND NOT EXISTS (SELECT 1 FROM json_each(claims_json)) "
    "FROM workflow_runs JOIN runs ON parent_run_id = id) "
)
_USAGE = "FROM runs JOIN workflow_usage u ON u.run_id = id"
_UNOWNED = (
    " LEFT JOIN workflow_usage_owners o ON (o.run_id, o.key, o.generation, o.turn) = (u.run_id, u.key, u.generation, u.turn)"
    " WHERE o.run_id IS NULL"
)


def count_unowned_usage(connection: sqlite3.Connection, run_id: str) -> int:
    """Return the number of unattributed rows already in this invocation's run subtree at admission."""
    return connection.execute(
        f"{_SUBTREE} SELECT COUNT(*) {_USAGE}{_UNOWNED}",
        (run_id,),
    ).fetchone()[0]


def legacy_invocation_usage(
    connection: sqlite3.Connection,
    run_id: str,
    owner: str,
    entries: list[dict[str, Any]],
    *,
    has_invocations: bool,
    unowned_at_admission: int | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Assign unowned usage when possible and otherwise report an ambiguous lower bound."""
    # LEGACY_COMPAT: Workflow usage before invocation ownership, including writers after rollback.
    # Legacy format: workflow_usage rows have no workflow_usage_owners links or workflow_invocations markers.
    # Last legacy release: v2026.12.282.
    # Handling: attribute unowned rows to the legacy origin or to an unchanged owner after rollback. A legacy
    # resume or later writer whose rows cannot be separated by invocation reports only a known lower bound.
    # Coverage: tests/test_workflow_run_store.py::test_preupgrade_live_resume_keeps_new_spend_as_a_lower_bound,
    # tests/test_workflow_run_store.py::test_preupgrade_start_combines_legacy_and_new_owned_usage,
    # tests/test_workflow_run_store.py::test_two_preupgrade_invocations_cannot_claim_the_combined_spend,
    # tests/test_workflow_run_store.py::test_legacy_parent_cannot_claim_an_independently_resumed_descendants_spend,
    # tests/test_workflow_run_store.py::test_rollback_writer_adds_usage_to_an_unchanged_invocation,
    # tests/test_workflow_run_store.py::test_rollback_writer_with_multiple_invocations_reports_a_lower_bound.
    rows = connection.execute(
        f"{_SUBTREE} SELECT u.usage_json, attached {_USAGE}{_UNOWNED if has_invocations else ''}",
        (run_id,),
    ).fetchall()
    if not rows:
        return entries, False

    run = connection.execute(
        "SELECT origin_job_id, owner, claims_json FROM workflow_runs WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    origin = owner == run["origin_job_id"]
    if unowned_at_admission is not None:
        if len(rows) <= unowned_at_admission:
            return entries, False  # The older rows do not belong to this invocation.
        # A continued original owner can recover the entire subtotal, but only if no contributing run changed
        # owners. An attempt number alone cannot separate late-reported spend from different invocations.
        if not (
            unowned_at_admission == 0
            and run["owner"] == owner
            and run["origin_job_id"] in (None, owner)
            and not json.loads(run["claims_json"])
            and all(attached for _, attached in rows)
        ):
            return entries, True
    else:
        claims = json.loads(run["claims_json"])
        if not origin:
            return entries, bool(entries or owner == run["owner"] or owner in claims)
        modern_admissions = (
            dict(
                connection.execute(
                    "SELECT owner, unowned_at_admission FROM workflow_invocations "
                    "WHERE run_id = ? AND unowned_at_admission IS NOT NULL",
                    (run_id,),
                ),
            )
            if has_invocations
            else {}
        )
        other_owners = {run["owner"], *claims} - {None, "null", owner}
        if other_owners - modern_admissions.keys() or (
            modern_admissions and len(rows) > min(modern_admissions.values())
        ):
            # Another legacy invocation, or unowned spend after a modern admission, makes the subtotal ambiguous.
            return entries, True
    # Historical ancestry can outlive nested ownership. Do not claim rows beyond a changed owner.
    entries.extend(json.loads(raw) for raw, attached in rows if attached)
    return entries, any(not attached for _, attached in rows)
