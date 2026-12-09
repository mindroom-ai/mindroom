"""Restart cleanup follows exact retained attempts without crossing follow-up turns."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from mindroom.delegation.audit import start_child_record
from mindroom.delegation.lifecycle import (
    child_run_context,
    finish_child_turn,
    note_child_run_id,
    reserve_child_turn,
    settle_child_response,
    start_child_turn,
)
from mindroom.delegation.records import DelegationRecordLocator, DelegationRecordOwner
from mindroom.delegation.recovery import _cancel_delegations, interrupt_child, read_child_run
from mindroom.delegation.sessions import load_retained_subagent_turn, reserve_subagent_turn, update_subagent_turn
from mindroom.delegation.state import DELEGATION_STATE_KEY, DelegationState, child_execution_identity, child_scope
from mindroom.delegation.storage import freeze_delegation_storage, open_child_storage
from mindroom.history.request_messages import scope_history_messages
from mindroom.history.run_checkpoint import save_run_checkpoint
from mindroom.history.storage import new_scope_session
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.llm.usage import ProviderCall, RunMetrics, TokenCounts
from mindroom.redaction import redact_sensitive_text
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.schema import quote_identifier
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from tests.approval_continuation_helpers import answered_calls
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.test_delegation_audit import _child, _config, _identity, _record_dir, _start
from tests.usage_helpers import usage_rows

if TYPE_CHECKING:
    from os import stat_result


@pytest.mark.asyncio
async def test_interrupting_an_empty_child_checkpoint_records_settled_usage(tmp_path: Path) -> None:
    """A restarted child keeps its settled request in the ledger without replaying the empty turn."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, paths)
    identity = _identity("child", child.session_id)
    storage = create_session_storage("child", config, paths, identity)
    scope = child_scope(child)
    session = new_scope_session(session_id=child.session_id, scope=scope)
    tokens = TokenCounts(input_tokens=7, output_tokens=11, total_tokens=18)
    call = ProviderCall(
        provider_attempt_id="child-attempt",
        provider="openai",
        started_at=1,
        duration_ms=25,
        outcome="completed",
        tokens=tokens,
    )
    checkpoint = RunRecord(
        run_id=child.run_id,
        agent_id="child",
        session_id=child.session_id,
        user_id=identity.requester_id,
        messages=[Message(role="user", content="Inspect the report")],
        metrics=RunMetrics(tokens=tokens),
        provider_calls=[call],
    )
    await save_run_checkpoint(storage, session, checkpoint)
    assert not usage_rows(storage, child.run_id)

    await interrupt_child(child, config=config, runtime_paths=paths, reason="Restarted", status="failed")

    [ledger] = usage_rows(storage, child.run_id)
    assert ledger["metrics"]["total_tokens"] == 18
    assert storage.run_provider_calls(child.session_id, [child.run_id], include_members=False) == (call,)
    assert (child.status, child.result) == ("failed", "Restarted")
    [stored] = storage.list_runs(child.session_id)
    assert (stored.status, stored.error) == (RunStatus.error, "Restarted")
    assert not scope_history_messages(
        [stored],
        scope=scope,
        num_history_runs=None,
        num_history_messages=None,
        max_tool_calls_from_history=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("followup", [False, True])
@pytest.mark.parametrize("removed_config", [False, True])
async def test_restart_cleanup_uses_latest_attempt_of_the_same_delegation(  # noqa: PLR0915
    tmp_path: Path,
    followup: bool,
    removed_config: bool,
) -> None:
    """A stale parent must settle its advanced attempt and descendants, but never a later turn."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    owner = _identity("leader", "parent-session")
    child = _child()
    child.subagent_id = uuid4().hex
    child.parent_requirement_id = "parent-pause"
    child.storage_bindings = freeze_delegation_storage(config, ("leader", "child"))
    await _start(child, config, paths)
    await reserve_subagent_turn(child, owner=owner, runtime_paths=paths, parent_run_id="parent-run")
    # The parent's last checkpoint still points at the previously paused attempt.
    child.status = "paused"
    parent = RunRecord(
        run_id="parent-run",
        metadata={DELEGATION_STATE_KEY: DelegationState(children=[child]).to_dict()},
    )
    original = replace(child)
    completed = RunRecord(
        agent_id="child",
        run_id=child.run_id,
        session_id=child.session_id,
        user_id=owner.requester_id,
        status=RunStatus.completed,
        content="Previous attempt finished",
    )
    if followup:
        await settle_child_response(child, completed, config=config, runtime_paths=paths)
        child = replace(
            child,
            delegation_id=uuid4().hex,
            previous_delegation_id=child.delegation_id,
            status="running",
            result=None,
            record_locator={},
        )
        await start_child_turn(
            child,
            parent_run_id="followup-parent-run",
            config=config,
            runtime_paths=paths,
            caller_execution_identity=owner,
        )
        await reserve_subagent_turn(child, owner=owner, runtime_paths=paths, parent_run_id="followup-parent-run")
    note_child_run_id(child, "advanced-run", paths, model_name="advanced-model")

    descendant = replace(
        child,
        delegation_id=uuid4().hex,
        subagent_id=uuid4().hex,
        previous_delegation_id=None,
        caller_agent_name="child",
        session_id="descendant-session",
        run_id="descendant-run",
        depth=2,
        execution_identity=serialize_tool_execution_identity(_identity("child", "descendant-session")),
        record_locator={},
        status="paused",
    )
    locator = await start_child_record(
        descendant,
        parent_run_id=child.run_id,
        config=config,
        runtime_paths=paths,
        caller_execution_identity=_identity("child", child.session_id),
        parent_delegation_id=child.delegation_id,
    )
    descendant.record_locator = locator.to_dict()
    await reserve_subagent_turn(
        descendant,
        owner=_identity("child", child.session_id),
        runtime_paths=paths,
        parent_run_id=child.run_id,
    )
    advanced = RunRecord(
        agent_id="child",
        run_id=child.run_id,
        session_id=child.session_id,
        user_id=owner.requester_id,
        status=RunStatus.paused,
        metadata={DELEGATION_STATE_KEY: DelegationState(children=[descendant]).to_dict()},
    )
    nested = RunRecord(
        agent_id="child",
        run_id=descendant.run_id,
        session_id=descendant.session_id,
        user_id=owner.requester_id,
        status=RunStatus.paused,
        tools=[ToolExecution(tool_call_id="pending", tool_name="shell", requires_confirmation=True)],
    )
    storage = create_session_storage("child", config, paths, _identity("child", child.session_id))
    for run, turn in ((completed, original), (advanced, child), (nested, descendant)):
        session = new_scope_session(session_id=turn.session_id, scope=child_scope(turn))
        storage.save_run(session, run, record_usage=False)
    record_dir = await _record_dir(child, config, paths)
    if removed_config:
        config = config.model_copy(update={"agents": {}})

    # Exact approval-source reads must still address the original attempt.
    original_run = await read_child_run(original, config, paths)
    assert original_run is not None
    assert original_run.content == "Previous attempt finished"
    await _cancel_delegations(
        parent,
        parent_run_id=parent.run_id,
        parent_owners=(owner,),
        config=config,
        runtime_paths=paths,
        reason="Stopped after restart",
    )

    retained = DelegationState.from_metadata(parent.metadata).children[0]
    assert retained.run_id == ("child-run" if followup else "advanced-run")
    assert retained.status == ("paused" if followup else "cancelled")
    model = "test-model" if followup else "advanced-model"
    assert (retained.model_name, retained.requested_model_name) == (model, model)
    for turn in (child, descendant):
        result = await read_child_run(turn, config, paths)
        assert result is not None
        assert result.status == (RunStatus.paused if followup else RunStatus.cancelled)
        if not followup:
            assert (result.content, result.error) == (None, "Stopped after restart")
            assert not any(tool.is_paused for tool in result.tools or ())
    handle = json.loads((paths.storage_root / "subagent_sessions" / f"{child.subagent_id}.json").read_text())["child"]
    assert handle["delegation_id"] == child.delegation_id
    assert handle["run_id"] == "advanced-run"
    assert (handle["model_name"], handle["requested_model_name"]) == ("advanced-model", "advanced-model")
    assert handle["status"] == ("running" if followup else "cancelled")
    audit = json.loads((record_dir / "run.json").read_text())
    assert audit["status"] == ("running" if followup else "cancelled")
    original_run = await read_child_run(original, config, paths)
    assert original_run is not None
    assert original_run.status == RunStatus.completed


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_status", ["paused", ["completed"]], ids=["stale", "unhashable"])
async def test_cancelling_a_paused_parent_repairs_an_already_settled_childs_audit(
    tmp_path: Path,
    parent_status: object,
) -> None:
    """The child completed before a crash left its audit record unfinished and its parent paused."""
    paths, config = test_runtime_paths(tmp_path), _config()
    owner = _identity("leader", "parent-session")
    child = replace(_child(), parent_requirement_id="parent-pause", status="paused")
    await _start(child, config, paths)
    await reserve_subagent_turn(child, owner=owner, runtime_paths=paths, parent_run_id="parent-run")
    parent = RunRecord(
        run_id="parent-run",
        metadata={DELEGATION_STATE_KEY: {"children": [{**asdict(child), "status": parent_status}]}},
    )
    retained = replace(child, status="completed", result="Child finished")
    await update_subagent_turn(retained, paths)
    records = DelegationRecordOwner(config, paths)
    locator = DelegationRecordLocator.from_dict(child.record_locator)
    assert records.read_primary_run(locator)["status"] == "running"

    await _cancel_delegations(
        parent,
        parent_run_id=parent.run_id,
        parent_owners=(owner,),
        config=config,
        runtime_paths=paths,
        reason="Stopped after restart",
    )

    run = records.read_primary_run(locator)
    assert (run["status"], run["output"]) == ("completed", "Child finished")
    [settled] = DelegationState.from_metadata(parent.metadata).children
    assert (settled.status, settled.result) == ("completed", "Child finished")


@pytest.mark.parametrize(
    "malformed",
    [
        *(
            pytest.param({name: None}, id=f"null-{name}")
            for name in ("children", "gates", "hooks", "pending_tools", "pending_tool_sources", "storage_bindings")
        ),
        pytest.param({"children": [[]]}, id="non-object-child"),
        pytest.param({"hooks": {"wait": None}}, id="non-object-hook"),
        pytest.param({"pending_tool_sources": {"card": None}}, id="non-object-source"),
    ],
)
def test_delegation_snapshot_rejects_malformed_runner_shapes(malformed: dict[str, object]) -> None:
    """Falsey or non-object persisted values must not be normalized into empty state."""
    with pytest.raises(TypeError, match="Invalid delegation snapshot"):
        DelegationState.from_metadata({DELEGATION_STATE_KEY: malformed})


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["metadata", "tool-row", "unsearchable-sessions"])
async def test_read_child_run_contains_store_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Child preflight and row decoding failures stay within the child-store boundary."""
    paths, config = test_runtime_paths(tmp_path), _config()
    child = _child()
    identity = child_execution_identity(child)
    storage = open_child_storage(config, paths, identity)
    if case == "unsearchable-sessions":
        lstat = Path.lstat

        def deny_child_stat(path: Path) -> stat_result:
            if path == storage.path:
                msg = "Cannot search child sessions directory"
                raise PermissionError(msg)
            return lstat(path)

        monkeypatch.setattr(Path, "lstat", deny_child_stat)
    else:
        run = RunRecord(
            run_id=child.run_id,
            session_id=child.session_id,
            user_id=identity.requester_id,
            tools=[ToolExecution(tool_call_id="tool", tool_name="example")],
        )
        storage.save_run(
            new_scope_session(session_id=child.session_id, scope=child_scope(child)),
            run,
            record_usage=False,
        )
        table, column = (
            (storage.names.log_runs, "metadata") if case == "metadata" else (storage.names.log_tools, "data")
        )
        query = f"UPDATE {quote_identifier(table)} SET {column} = ? WHERE run_id = ?"  # noqa: S608
        with storage.transaction(write=True, session_id=child.session_id) as connection:
            assert connection.execute(query, ('["bad"]', child.run_id)).rowcount == 1

    if case == "metadata":
        with pytest.raises(TypeError, match="Delegation run metadata must be a JSON object"):
            await read_child_run(child, config, paths)
    else:
        with pytest.raises(RuntimeError, match="Cannot access child conversation storage") as caught:
            await read_child_run(child, config, paths)
        assert isinstance(caught.value.__cause__, AttributeError if case == "tool-row" else PermissionError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owns_turn", "status", "warns"),
    [(True, "completed", False), (False, "paused", True), (False, "completed", False), (False, ["completed"], True)],
)
async def test_cancellation_uses_retained_ownership_and_status(
    tmp_path: Path,
    owns_turn: bool,
    status: object,
    warns: bool,
) -> None:
    """Only a retained child can establish that a turn ended; unverified terminal snapshots are quiet."""
    paths, config = test_runtime_paths(tmp_path), _config()
    owner = _identity("leader", "parent-session")
    child = replace(_child(), parent_requirement_id="parent-pause", status="paused")
    binding = "parent-run" if owns_turn else "another-parent"
    await reserve_subagent_turn(child, owner=owner, runtime_paths=paths, parent_run_id=binding)
    parent = RunRecord(
        run_id="parent-run",
        metadata={DELEGATION_STATE_KEY: {"children": [{**asdict(child), "status": status, "result": "Forged result"}]}},
    )
    with capture_logs() as logs:
        await _cancel_delegations(
            parent,
            parent_run_id=parent.run_id,
            parent_owners=(owner,),
            config=config,
            runtime_paths=paths,
            reason="Stopped",
        )
    context = ("warning", parent.run_id, child.subagent_id, child.delegation_id)
    assert [
        (row["log_level"], row["parent_run_id"], row["subagent_id"], row["delegation_id"])
        for row in logs
        if row["event"] == "delegation_cancel_unverified_child"
    ] == ([context] if warns else [])
    retained = await load_retained_subagent_turn(child, paths)
    assert retained is not None
    assert (retained.status, retained.result) == (("cancelled", "Stopped") if owns_turn else ("paused", None))


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped_in_snapshot", [False, True])
async def test_recovery_keeps_budget_stop_from_either_snapshot(tmp_path: Path, stopped_in_snapshot: bool) -> None:
    """Settling a stale job view preserves evidence of a budget stop from the retained turn or the job itself."""
    paths, config = test_runtime_paths(tmp_path), _config()
    retained = replace(_child(), budget_stopped=stopped_in_snapshot)
    stale = replace(retained, budget_stopped=not stopped_in_snapshot)
    await reserve_child_turn(
        retained,
        owner=_identity("leader", "parent-session"),
        runtime_paths=paths,
        parent_run_id=None,
    )
    await _start(retained, config, paths)

    await interrupt_child(stale, config=config, runtime_paths=paths, reason="Restarted")

    assert stale.budget_stopped


@pytest.mark.asyncio
async def test_reservation_adopts_distinct_budgeted_and_requested_models(tmp_path: Path) -> None:
    """Advancing an attempt on the same budgeted model does not turn the downgrade into a model switch."""
    paths = test_runtime_paths(tmp_path)
    owner = _identity("leader", "parent-session")
    child = replace(_child(), model_name="budget-model", requested_model_name="requested-model")
    stale = replace(child, model_name="stale-model", requested_model_name="stale-request", status="paused")
    await reserve_child_turn(child, owner=owner, runtime_paths=paths, parent_run_id=None)
    note_child_run_id(child, "advanced-run", paths, model_name="budget-model")

    await reserve_child_turn(stale, owner=owner, runtime_paths=paths, parent_run_id=None)

    assert (stale.run_id, stale.model_name, stale.requested_model_name) == (
        "advanced-run",
        "budget-model",
        "requested-model",
    )
    assert stale.status == "paused"

    followup = replace(child, delegation_id="follow-up")
    with pytest.raises(ValueError, match="Cannot adopt a retained attempt from a different delegation turn"):
        stale.adopt_retained_attempt(followup)


@pytest.mark.asyncio
async def test_start_child_turn_records_live_audit_parent(tmp_path: Path) -> None:
    """Audit ancestry comes from the active child scope, not a caller-supplied ID."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    parent = _child()
    await start_child_turn(
        parent,
        parent_run_id="parent-run",
        config=config,
        runtime_paths=paths,
        caller_execution_identity=_identity("leader", "parent-session"),
    )
    nested = replace(parent, delegation_id="nested", caller_agent_name="child", depth=2, record_locator={})
    async with child_run_context(parent, config=config, runtime_paths=paths):
        await start_child_turn(
            nested,
            parent_run_id=parent.run_id,
            config=config,
            runtime_paths=paths,
            caller_execution_identity=_identity("child", parent.session_id),
        )

    for child, parent_id in ((parent, None), (nested, parent.delegation_id)):
        record_dir = await _record_dir(child, config, paths)
        assert json.loads((record_dir / "run.json").read_text())["parent_delegation_id"] == parent_id


@pytest.mark.asyncio
async def test_a_failed_child_settled_from_its_stored_record_hands_over_its_redacted_reason(tmp_path: Path) -> None:
    """A child's failed run read back after a restart has only its stored content, the raw error; it is redacted."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    child.storage_bindings = freeze_delegation_storage(config, ("leader", "child"))
    await start_child_turn(
        child,
        parent_run_id="parent-run",
        config=config,
        runtime_paths=paths,
        caller_execution_identity=_identity("leader", "parent-session"),
    )
    raw = "provider down: api_key=example-secret"
    stored = RunRecord.from_dict(
        RunRecord(run_id=child.run_id, session_id=child.session_id, status=RunStatus.error, content=raw).to_dict(),
    )

    await settle_child_response(child, stored, config=config, runtime_paths=paths)

    assert (child.status, child.result) == ("failed", redact_sensitive_text(raw))
    assert "example-secret" not in str(child.result)


@pytest.mark.asyncio
async def test_a_child_that_plants_a_directory_over_its_record_export_is_still_settled(tmp_path: Path) -> None:
    """The approval decision commits, and cancelling from a stale parent snapshot of a failed child returns."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    child.parent_requirement_id = "parent-pause"
    child.storage_bindings = freeze_delegation_storage(config, ("leader", "child"))
    owner = _identity("leader", "parent-session")
    await start_child_turn(
        child,
        parent_run_id="parent-run",
        config=config,
        runtime_paths=paths,
        caller_execution_identity=owner,
    )
    await reserve_subagent_turn(child, owner=owner, runtime_paths=paths, parent_run_id="parent-run")
    handle = await DelegationRecordOwner(config, paths).reopen(DelegationRecordLocator.from_dict(child.record_locator))
    (handle.child_workspace / handle.scoped_path / "run.json").unlink()
    (handle.child_workspace / handle.scoped_path / "run.json").mkdir()
    paused = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        status=RunStatus.paused,
        tools=[ToolExecution(tool_call_id="gated", tool_name="shell", requires_confirmation=True)],
    )

    await settle_child_response(
        child,
        paused,
        config=config,
        runtime_paths=paths,
        approval_calls=answered_calls(["gated"], approved=True),
    )
    # The parent's stored snapshot still holds the paused child after the child's failure settled its record.
    parent = RunRecord(
        run_id="parent-run",
        metadata={DELEGATION_STATE_KEY: DelegationState(children=[replace(child)]).to_dict()},
    )
    await finish_child_turn(child, config=config, runtime_paths=paths, status="failed", reason="Child failed")
    await _cancel_delegations(
        parent,
        parent_run_id=parent.run_id,
        parent_owners=(owner,),
        config=config,
        runtime_paths=paths,
        reason="Stopped",
    )

    assert DelegationState.from_metadata(parent.metadata).children[0].status == "failed"
    events = [json.loads(line) for line in (handle.state_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "approval_decision" in [event["kind"] for event in events]
    assert (events[-1]["kind"], events[-1]["data"]["status"]) == ("delegation_finished", "failed")
