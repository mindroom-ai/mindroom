"""Paused runs earlier releases stored twice, as tool rows and as requirements, folded into one copy at layout 8.

A paused run once kept each confirmation twice: its tool row and a copy in the row's ``requirements`` column.
A paused team row also copied each paused member call, naming the member.

``fold_run_requirements`` folds every row in the write transaction that moves a database to layout version 8;
``fold_requirements`` folds one run dict the same way, for the Agno-layout conversion, whose paused team rows embed
their member runs. Worker code can write conversation databases, so a row that does not decode keeps its tool rows.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from mindroom.llm.runs import RunStatus
from mindroom.session_storage.codec import decode_json, decoded_mapping
from mindroom.session_storage.schema import quote_identifier

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Mapping

    from mindroom.session_storage.schema import TableNames


# LEGACY_COMPAT: Paused runs that store each paused call a second time, in their ``requirements``.
# Legacy format: a `requirements` column or Agno-layout key listing copies of the waiting tool executions.
# Last legacy release: v2026.10.752; the next release records confirmation on the tool execution alone.
# Handling: fold each confirmation into its matching paused tool row, including member rows named by the team;
#   then clear the requirements column. Resolved and unmatched entries do not replace waiting calls.
# Coverage: tests/session_storage/test_legacy_run_requirements.py::test_a_decision_only_the_requirement_held_reaches_its_call,
#   tests/session_storage/test_legacy_run_requirements.py::test_the_paused_call_under_the_id_takes_the_requirement_and_a_delegation_call_its_id,
#   tests/session_storage/test_legacy_run_requirements.py::test_a_resolved_requirement_never_takes_a_later_call_that_reuses_its_id,
#   tests/session_storage/test_legacy_run_requirements.py::test_an_entry_no_paused_call_matches_folds_into_nothing,
#   tests/session_storage/test_legacy_run_requirements.py::test_an_entry_whose_ids_are_not_text_folds_into_nothing,
#   tests/session_storage/test_legacy_run_requirements.py::test_a_member_s_entry_without_its_run_never_takes_the_leader_s_call,
#   tests/session_storage/test_legacy_run_requirements.py::test_a_worker_written_entry_with_a_list_for_its_member_run_does_not_stop_the_upgrade,
#   tests/session_storage/test_legacy_run_requirements.py::test_a_team_row_s_copy_of_a_member_call_folds_over_the_member_s_own,
#   tests/session_storage/test_legacy_run_requirements.py::test_a_paused_agent_row_keeps_each_call_once,
#   tests/session_storage/test_legacy_run_requirements.py::test_a_paused_team_row_waits_on_its_member_s_call_from_the_member_row,
#   tests/session_storage/test_legacy_run_requirements.py::test_a_member_row_s_own_requirement_folds_whatever_its_team_row_copied,
#   tests/agent_loop/test_run.py::test_a_run_an_earlier_release_paused_with_its_call_stored_twice_resumes_after_the_upgrade,
#   tests/agent_loop/test_run.py::test_a_run_paused_again_on_a_reused_call_id_before_the_upgrade_resumes_after_it,
#   tests/teams/test_continue_team.py::test_a_team_row_an_earlier_release_paused_with_its_member_call_copied_resumes_after_the_upgrade,
#   tests/teams/test_continue_team.py::test_a_member_paused_again_on_a_reused_call_id_before_the_upgrade_resumes_after_it,
#   tests/session_storage/test_legacy_agno3_conversion.py::test_a_paused_team_runs_embedded_members_become_its_member_rows,
#   tests/session_storage/test_legacy_agno3_conversion.py::test_an_embedded_member_s_own_requirement_folds_into_its_call,
#   tests/session_storage/test_legacy_agno3_conversion.py::test_a_team_row_s_copy_takes_the_embedded_member_call_its_member_s_entry_took
_PAUSED = RunStatus.paused.value


def fold_requirements(
    run: dict[str, Any],
    members: Mapping[str, dict[str, Any]],
    claims: dict[int, dict[str, int]],
) -> None:
    """Fold the ``requirements`` of ``run``, a paused run's stored dict, into the calls they copy, then drop them.

    ``members`` holds a paused team run's paused member run dicts by run id, whose own requirements fold first; an
    entry naming one of them folds into that member's tool executions. Only an entry whose copy still waits folds:
    earlier releases kept a resolved requirement across a resume, beside a later one that may reuse its call id, and
    the call it resolved holds what it stores. ``claims`` holds, by the identity of each run dict folded into, the tool
    row each entry id took, which one fold of a team row and its members shares.
    """
    entries = run.pop("requirements", None)
    if not isinstance(entries, list):
        return
    for entry in cast("list[Any]", entries):
        if not isinstance(entry, dict) or not isinstance(call := entry.get("tool_execution"), dict):
            continue
        member_run_id = entry.get("member_run_id")
        # Worker code can write the row, so an entry whose ids are not text folds into nothing, as one without them, and
        # so does one naming a member but not its run, which no release wrote and which must not take the team's call.
        if (
            not isinstance(entry.get("id"), str)
            or not isinstance(call.get("tool_call_id"), str)
            or not call["tool_call_id"]
            or not (member_run_id is None or isinstance(member_run_id, str))
            or (member_run_id is None and entry.get("member_agent_id") is not None)
            or not _paused_call(call)
        ):
            continue
        owner = run if member_run_id in (None, run.get("run_id")) else members.get(member_run_id)
        if owner is not None:
            _fold_entry(entry, call, owner, claims.setdefault(id(owner), {}))


def _fold_entry(entry: dict[str, Any], call: dict[str, Any], owner: dict[str, Any], claimed: dict[str, int]) -> None:
    """Put the waiting call ``entry`` copies, with its decision, over the paused tool execution it repeats.

    That is the row the entry's id already took (``claimed``), as a team row's copy follows its member's own entry, else
    the first paused row under its call id that no entry took: a provider may reuse a call id within a run, and a run's
    entries list its waiting calls in call order.
    """
    folded = dict(call)
    if (confirmation := entry.get("confirmation")) is not None and folded.get("confirmed") is None:
        folded["confirmed"] = confirmation
        if confirmation is False and (note := entry.get("confirmation_note")) is not None:
            folded["confirmation_note"] = note
    tools = owner.get("tools")
    if not isinstance(tools, list):
        return
    target = claimed.get(entry["id"])
    if target is None:
        taken = set(claimed.values())
        calls = [(index, cast("dict[str, Any]", tool)) for index, tool in enumerate(tools) if isinstance(tool, dict)]
        target = next(
            (
                index
                for index, tool in calls
                if index not in taken and tool.get("tool_call_id") == folded["tool_call_id"] and _paused_call(tool)
            ),
            None,
        )
    if target is not None:
        tools[target] = folded
        claimed[entry["id"]] = target


def _paused_call(tool: dict[str, Any]) -> bool:
    return bool(tool.get("requires_confirmation"))


def fold_run_requirements(connection: sqlite3.Connection, names: TableNames) -> None:
    """Fold every paused run's requirements into its tool rows in the caller's write transaction, then clear them."""
    runs = quote_identifier(names.log_runs)
    # Member rows first, so a paused team row's copies of its members' calls fold over what the members' rows hold.
    paused = connection.execute(
        f"SELECT run_id, requirements FROM {runs} "  # noqa: S608
        "WHERE status = ? AND requirements IS NOT NULL ORDER BY parent_run_id IS NULL",
        (_PAUSED,),
    ).fetchall()
    loaded: dict[str, _StoredRun] = {}
    claims: dict[int, dict[str, int]] = {}
    for run_id, raw_requirements in paused:
        run = _load(connection, names, run_id, raw_requirements, loaded)
        if run is None:
            continue
        members = {
            member_id: member.run
            for (member_id,) in connection.execute(
                f"SELECT run_id FROM {runs} WHERE parent_run_id = ? AND status = ?",  # noqa: S608
                (run_id, _PAUSED),
            )
            if (member := _load(connection, names, member_id, None, loaded)) is not None
        }
        fold_requirements(run.run, members, claims)
    tools = quote_identifier(names.log_tools)
    for run_id, run in loaded.items():
        for position, (tool, data) in enumerate(zip(run.run["tools"], run.stored_tools, strict=True)):
            if tool != decoded_mapping(data):
                connection.execute(
                    f"UPDATE {tools} SET data = ? WHERE run_id = ? AND ord = ?",  # noqa: S608
                    (json.dumps(tool), run_id, position),
                )
    connection.execute(f"UPDATE {runs} SET requirements = NULL WHERE requirements IS NOT NULL")  # noqa: S608


@dataclass(frozen=True, slots=True)
class _StoredRun:
    """One run as the fold reads it: its id, tool executions, and requirements as a run dict, and its tool rows."""

    run: dict[str, Any]
    stored_tools: list[str]


def _load(
    connection: sqlite3.Connection,
    names: TableNames,
    run_id: str,
    raw_requirements: object,
    loaded: dict[str, _StoredRun],
) -> _StoredRun | None:
    """Return run ``run_id`` from ``loaded``, else read and keep it there; None when one of its rows does not decode."""
    if run_id in loaded:
        return loaded[run_id]
    rows = connection.execute(
        f"SELECT data FROM {quote_identifier(names.log_tools)} WHERE run_id = ? ORDER BY ord",  # noqa: S608
        (run_id,),
    ).fetchall()
    tools = [decoded_mapping(data) for (data,) in rows]
    if any(tool is None for tool in tools):
        return None
    run: dict[str, Any] = {"run_id": run_id, "tools": tools}
    if raw_requirements is not None:
        try:
            run["requirements"] = decode_json(cast("str", raw_requirements))
        except (RecursionError, TypeError, ValueError):
            return None
    loaded[run_id] = _StoredRun(run, [data for (data,) in rows])
    return loaded[run_id]


__all__ = ["fold_requirements", "fold_run_requirements"]
