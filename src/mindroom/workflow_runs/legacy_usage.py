"""Read workflow usage recorded before invocation-level attribution."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import sqlite3

__all__ = ["legacy_invocation_usage"]


def legacy_invocation_usage(
    connection: sqlite3.Connection,
    run_id: str,
    owner: str,
    entries: list[dict[str, Any]],
    *,
    has_invocations: bool,
) -> tuple[list[dict[str, Any]], bool]:
    """Assign pre-upgrade usage or flag an ambiguous lower bound."""
    # LEGACY_COMPAT: Workflow usage before invocation ownership.
    # Legacy format: workflow_usage rows have no workflow_usage_owners links or workflow_invocations markers.
    # Last legacy release: v2026.12.282.
    # Handling: assign unowned rows to the original invocation; a legacy resume reports only its known lower bound.
    # Coverage: tests/test_workflow_run_store.py::test_preupgrade_live_resume_keeps_new_spend_as_a_lower_bound,
    # tests/test_workflow_run_store.py::test_preupgrade_start_combines_legacy_and_new_owned_usage.
    run = connection.execute(
        "SELECT origin_job_id, owner, claims_json FROM workflow_runs WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    if run is None:
        return entries, False
    origin = owner == run["origin_job_id"]
    if not (origin or entries or owner == run["owner"] or owner in json.loads(run["claims_json"])):
        return entries, False
    unowned = (
        " LEFT JOIN workflow_usage_owners USING (run_id, key, generation, turn) WHERE workflow_usage_owners.run_id IS NULL"
        if has_invocations
        else ""
    )
    rows = connection.execute(
        "WITH RECURSIVE runs(id) AS (SELECT ? UNION ALL SELECT run_id FROM workflow_runs JOIN runs ON parent_run_id = id) "  # noqa: S608 - fixed clauses
        f"SELECT usage_json FROM workflow_usage JOIN runs ON workflow_usage.run_id = id{unowned}",
        (run_id,),
    )
    if origin:
        entries.extend(json.loads(raw) for (raw,) in rows)
        return entries, False
    return entries, rows.fetchone() is not None
