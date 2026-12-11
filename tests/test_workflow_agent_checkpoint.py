"""Budget checkpoints read retained job attempts and the spend in their conversation store."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from math import nextafter
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.budgets.run_budget import lookup_workflow_budget_binding
from mindroom.config.models import ModelPricing
from mindroom.delegation.background import DELEGATION_VETOED_KEY, child_snapshot
from mindroom.delegation.cost import receipts_metadata
from mindroom.delegation.lifecycle import DelegationPendingError, NodeAdmissionRefusal
from mindroom.delegation.state import SPENT_RUNS_KEY, SPENT_WORKFLOW_TURNS_KEY, child_scope
from mindroom.delegation.storage import open_child_storage
from mindroom.history.storage import new_scope_session
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import ProviderCall, RunMetrics
from mindroom.run_metadata_keys import CONTINUED_RUNS_METADATA_KEY, LEGACY_COST_ID, SUBAGENT_COST_RUN_METADATA_KEY
from mindroom.session_storage.store import ConversationStore
from mindroom.tool_jobs.runtime import BackgroundJob, JobClaim, ToolJobRuntime
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.workflow_runs import agent_nodes
from mindroom.workflow_runs.agent_nodes import AgentRuntime
from mindroom.workflow_runs.models import DispatchHandle, WorkflowNode, WorkflowNodeState
from tests.support.sessions import persist_runs
from tests.tool_job_helpers import job_child, job_owner
from tests.workflow_helpers import usd_usage, workflow_stack

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from mindroom.llm.runs import AnyRunRecord
    from mindroom.workflow_runs.models import WorkflowRun
    from tests.workflow_helpers import WorkflowStack


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[WorkflowStack]:
    """A workflow store, with the helper identity available for reading agent checkpoints."""
    with workflow_stack(tmp_path, other_agents=("helper",), pricing=ModelPricing(input=1.0, output=1.0)) as harness:
        yield harness


@pytest.mark.asyncio
async def test_completed_turn_rounding_keeps_spend_known(stack: WorkflowStack) -> None:
    """Recovering a completed turn's own subtotal and receipts can differ by one float step."""
    run = stack.reserve(max_cost_usd=1.0)
    owner = replace(job_owner(), agent_name="watcher")
    child = replace(
        job_child(),
        child_agent_name="helper",
        cost_usd=0.1 + 0.2,
        subagents_cost_usd=0.2,
    )
    identity = replace(owner, agent_name=child.child_agent_name, session_id=child.session_id)
    child.execution_identity = serialize_tool_execution_identity(identity)
    job = BackgroundJob(
        job_id="job",
        owner=owner,
        tool_name="run_subagent",
        depth=0,
        kind="delegation",
        status="completed",
        adapter={"child": child_snapshot(child)},
    )
    node = WorkflowNode(
        run_id=run.run_id,
        key="@0",
        lane="main",
        kind="agent",
        idx=0,
        digest="digest",
        request={},
        attempt=run.attempt,
        state=WorkflowNodeState.RUNNING,
        handle=DispatchHandle("job", job.job_id, True),
    )
    receipt_usd = nextafter(0.2, 0.0)
    record = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        user_id=identity.requester_id,
        agent_id=child.child_agent_name,
        status=RunStatus.completed,
        model="test-model",
        model_provider="OpenAI",
        messages=[
            Message(role="assistant", content="Done", meta=MessageMeta(model=ModelProvenance("test-model", "OpenAI"))),
        ],
        metrics=RunMetrics(tokens=usd_usage(0.1).tokens),
        metadata=receipts_metadata({"received": receipt_usd}),
    )
    config, paths = stack.context.config, stack.context.runtime_paths
    storage = open_child_storage(config, paths, identity)
    persist_runs(storage, new_scope_session(session_id=child.session_id, scope=child_scope(child)), record)
    runtime = AgentRuntime(Mock(spec=ToolJobRuntime, retained_job=Mock(return_value=job)), config, paths)

    [checkpoint] = await runtime.budget_checkpoints(node)
    outcome, usage = await agent_nodes._job_outcome(job, runtime, run, node)
    assert not isinstance(outcome, Exception)
    assert outcome.kind == "completed"
    [(_, _, own), (_, _, descendants)] = usage
    assert (checkpoint.unknown, own.get("cost_unknown", False), descendants.get("cost_unknown", False)) == (
        False,
        False,
        False,
    )
    assert checkpoint.receipts.receipts == {"received": receipt_usd}
    assert not checkpoint.receipts.unknown


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["billed-predecessor", "locked-predecessor", "missing-turns"])
async def test_retained_spend_survives_settlement_and_rebuild(  # noqa: PLR0915 - compare the same spend before and after posting
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """Checkpoint recovery and settlement agree, and rebuilding after posting does not add the spend twice."""
    context = stack.context
    run = stack.reserve(max_cost_usd=1.0)
    owner = replace(job_owner(), agent_name="watcher")
    child = replace(job_child(), run_id="vetoed", child_agent_name="helper", caller_agent_name=owner.agent_name)
    identity = replace(owner, agent_name=child.child_agent_name, session_id=child.session_id)
    child.execution_identity = serialize_tool_execution_identity(identity)
    child.workflow_run_id, child.workflow_node_key, child.workflow_generation = run.run_id, "@0", 1
    veto = scenario != "missing-turns"
    if not veto:
        child.cost_usd = 0.4
        child.subagents_cost_usd = 0.15

    job = BackgroundJob(
        job_id="job",
        owner=owner,
        tool_name="continue_subagent",
        depth=0,
        kind="delegation",
        status="failed",
        adapter={
            "child": child_snapshot(child),
            SPENT_RUNS_KEY: ["stopped"],
            SPENT_WORKFLOW_TURNS_KEY: {"stopped": ["previous-delegation", 1.0]},
        },
    )
    node = WorkflowNode(
        run_id=run.run_id,
        key="@0",
        lane="main",
        kind="agent",
        idx=0,
        digest="digest",
        request={},
        attempt=2,
        state=WorkflowNodeState.RUNNING,
        handle=DispatchHandle("job", job.job_id, True),
    )
    node = stack.store.put_node(node, run.epoch)
    if veto:
        job.adapter[DELEGATION_VETOED_KEY] = True
        charge = ProviderCall(
            provider_attempt_id="priced-attempt",
            provider="openai",
            started_at=1.0,
            duration_ms=1.0,
            outcome="failed",
            cost_usd=0.4,
        )
        billed = RunRecord(
            run_id="billed",
            session_id=child.session_id,
            user_id=identity.requester_id,
            agent_id=child.child_agent_name,
            status=RunStatus.error,
            provider_calls=[charge],
        )
        stopped = replace(
            billed,
            run_id="stopped",
            provider_calls=[],
            metadata={CONTINUED_RUNS_METADATA_KEY: ["billed"]},
        )
        vetoed = replace(billed, run_id=child.run_id, provider_calls=[replace(charge, cost_usd=0.9)])
        storage = open_child_storage(context.config, context.runtime_paths, identity)
        session = new_scope_session(session_id=child.session_id, scope=child_scope(child))
        persist_runs(storage, session, billed, stopped, vetoed)

    runtime = AgentRuntime(
        Mock(spec=ToolJobRuntime, retained_job=Mock(return_value=job)),
        context.config,
        context.runtime_paths,
    )
    stack.engine.agents = lambda: runtime
    if not veto:
        earlier, final = await runtime.budget_checkpoints(node)
        # The legacy adapter knows no spend; it must not borrow the final snapshot's amounts.
        assert (earlier.cost, earlier.receipts.usd) == (None, None)
        assert (final.cost, final.receipts.usd, final.unknown) == (pytest.approx(0.25), 0.15, True)
        assert final.receipts.unknown
    if scenario == "locked-predecessor":
        read_calls = ConversationStore.run_provider_calls

        def busy(
            store: ConversationStore,
            session_id: str,
            run_ids: Sequence[str],
            *,
            include_members: bool,
        ) -> tuple[ProviderCall, ...]:
            if session_id == child.session_id and "billed" in run_ids:
                msg = "database is locked"
                raise sqlite3.OperationalError(msg)
            return read_calls(store, session_id, run_ids, include_members=include_members)

        with monkeypatch.context() as lock:
            lock.setattr(ConversationStore, "run_provider_calls", busy)
            with pytest.raises(DelegationPendingError):
                await stack.engine.ensure_run_budget(run)
            assert lookup_workflow_budget_binding(run.run_id) is None
    await stack.engine.ensure_run_budget(run)
    binding = lookup_workflow_budget_binding(run.run_id)
    assert binding is not None
    assert binding.budget.total_spend_usd == pytest.approx(0.4)
    assert binding.budget.meter_snapshot().partial

    _, usage = await agent_nodes._job_outcome(job, runtime, run, node)
    await agent_nodes.write_turn_usage(stack.store, node, run.epoch, usage)
    assert stack.store.node_usage(run.run_id, node.key, node.generation)["cost_usd"] == pytest.approx(0.4)
    stack.engine.unbind_run_budget(run.run_id)
    # Leave the handle live to simulate shutdown after posting but before settling the node.
    await stack.engine.ensure_run_budget(run)
    rebuilt = lookup_workflow_budget_binding(run.run_id)
    assert rebuilt is not None
    assert rebuilt.budget.total_spend_usd == pytest.approx(0.4)
    stack.engine.unbind_run_budget(run.run_id)


def _continued_job(
    stack: WorkflowStack,
    own: tuple[float | None, float | None],
    descendants: tuple[float, float],
    *,
    cap: float = 1.0,
) -> tuple[AgentRuntime, BackgroundJob, WorkflowRun, WorkflowNode]:
    """Save two turns whose retained own and descendant charges sum to $1."""
    context = stack.context
    run = stack.reserve(max_cost_usd=cap, attempt=2)
    owner = replace(job_owner(), agent_name="watcher")
    child = replace(
        job_child(),
        run_id="final",
        delegation_id="final-delegation",
        child_agent_name="helper",
        caller_agent_name=owner.agent_name,
        workflow_run_id=run.run_id,
        workflow_node_key="@0",
        workflow_generation=1,
        cost_usd=0.5,
        subagents_cost_usd=0.25,
    )
    identity = replace(owner, agent_name=child.child_agent_name, session_id=child.session_id)
    child.execution_identity = serialize_tool_execution_identity(identity)
    job = BackgroundJob(
        job_id="job",
        owner=owner,
        tool_name="continue_subagent",
        depth=0,
        kind="delegation",
        status="failed",
        adapter={
            "child": child_snapshot(child),
            SPENT_RUNS_KEY: ["earlier"],
            SPENT_WORKFLOW_TURNS_KEY: {"earlier": ["earlier-delegation", None, 0.375, 0.125]},
        },
    )
    node = stack.store.put_node(
        WorkflowNode(
            run_id=run.run_id,
            key="@0",
            lane="main",
            kind="agent",
            idx=0,
            digest="digest",
            request={},
            attempt=run.attempt,
            state=WorkflowNodeState.RUNNING,
            handle=DispatchHandle("job", job.job_id, True),
        ),
        run.epoch,
    )
    records = [
        RunRecord(
            run_id=run_id,
            session_id=child.session_id,
            user_id=identity.requester_id,
            agent_id=child.child_agent_name,
            status=RunStatus.error,
            model="test-model",
            model_provider="OpenAI",
            metrics=RunMetrics(tokens=usd_usage(cost).tokens) if cost is not None else None,
            metadata=metadata,
        )
        for run_id, cost, metadata in zip(
            ("earlier", "final"),
            own,
            (receipts_metadata({"intact": descendants[0]}), {SUBAGENT_COST_RUN_METADATA_KEY: descendants[1]}),
            strict=True,
        )
    ]
    storage = open_child_storage(context.config, context.runtime_paths, identity)
    persist_runs(storage, new_scope_session(session_id=child.session_id, scope=child_scope(child)), *records)
    runtime = AgentRuntime(
        Mock(spec=ToolJobRuntime, retained_job=Mock(return_value=job)),
        context.config,
        context.runtime_paths,
    )
    stack.engine.agents = lambda: runtime
    return runtime, job, run, node


async def _assert_rebuild_blocks_admission(
    stack: WorkflowStack,
    run: WorkflowRun,
    node: WorkflowNode,
    *,
    spent: float = 1.0,
    partial: bool = True,
) -> None:
    assert stack.store.node_usage(run.run_id, node.key, node.generation)["cost_usd"] == pytest.approx(spent)
    stack.engine.unbind_run_budget(run.run_id)
    # Leave the settled job handle live: the durable postings must replace, not add to, its checkpoints.
    fresh = replace(node, key="@1", idx=1, handle=None)
    refused = await stack.engine.admit_node_turn(run.run_id, fresh.key, fresh.generation, new_node=fresh)
    assert isinstance(refused, NodeAdmissionRefusal)
    assert refused.limit is not None
    assert refused.limit.remaining_usd == 0
    rebuilt = lookup_workflow_budget_binding(run.run_id)
    assert rebuilt is not None
    assert rebuilt.budget.total_spend_usd == pytest.approx(spent)
    assert rebuilt.budget.meter_snapshot().partial is partial
    stack.engine.unbind_run_budget(run.run_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("unreadable", ["earlier", "final", "job-result"])
@pytest.mark.parametrize("backend", ["sqlite", "postgres", "postgres-pool"])
async def test_settlement_keeps_spend_when_a_read_raises(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    unreadable: str,
    backend: str,
) -> None:
    """An unreadable outcome releases the wait without losing spend on either turn."""
    result_unreadable = unreadable == "job-result"
    # Only the readable $1.15, not the $1 retained floor, can block a $1.10 cap.
    earlier_own, cap = (0.525, 1.10) if result_unreadable else (0.375, 1.0)
    runtime, job, run, node = _continued_job(stack, (earlier_own, 0.25), (0.125, 0.25), cap=cap)
    claim = JobClaim("test-claim")
    message = "unreadable database"
    if backend == "postgres":
        error = pytest.importorskip("psycopg").OperationalError(message)
    elif backend == "postgres-pool":
        error = pytest.importorskip("psycopg_pool").PoolClosed(message)
    else:
        error = sqlite3.DatabaseError(message)
    read_run = ConversationStore.get_run

    def get_run(store: ConversationStore, run_id: str) -> AnyRunRecord | None:
        if run_id == unreadable:
            raise error
        return read_run(store, run_id)

    log = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(agent_nodes.logger, "exception", log)
        if result_unreadable:
            patch.setattr(agent_nodes, "_job_result", AsyncMock(side_effect=error))
        else:
            patch.setattr(ConversationStore, "get_run", get_run)
        if unreadable == "final":
            job.adapter[agent_nodes._WORKFLOW_TIMED_OUT_KEY] = True
            job = replace(job, result="Timed-out job failure")
        outcome, usage, returned_claim = await agent_nodes._read_claimed_job(job, claim, runtime, run, node)
    assert outcome.kind == "indeterminate"
    assert outcome.cause == ("timeout" if unreadable == "final" else None)
    assert outcome.text.endswith(message)
    if unreadable == "final":
        assert "Timed-out job failure" in outcome.text
    else:
        assert outcome.text == message
    assert returned_claim is None
    runtime.jobs.release_wait.assert_awaited_once_with(job.job_id, claim)
    log.assert_called_once()
    assert log.call_args.args == ("workflow_agent_outcome_unreadable",)
    assert [(key, attempt, entry["cost_usd"]) for key, attempt, entry in usage] == [
        ("cut:earlier", 1, earlier_own),
        ("cut:sub:earlier", 1, 0.125),
        (1, 2, 0.25),
        ("sub:final-delegation", 2, 0.25),
    ]
    own_entries = {key: entry for key, _, entry in usage}
    assert own_entries["cut:earlier"]["cost_unknown"] is (unreadable == "earlier")
    assert own_entries[1]["cost_unknown"] is (unreadable == "final")
    await agent_nodes.write_turn_usage(stack.store, node, run.epoch, usage)
    spent = 1.15 if result_unreadable else 1.0
    await _assert_rebuild_blocks_admission(stack, run, node, spent=spent, partial=not result_unreadable)


@pytest.mark.asyncio
async def test_readable_turns_cannot_reopen_spent_headroom(stack: WorkflowStack) -> None:
    """Pruned calls and partial receipts restore the retained floors without recharging intact receipts."""
    runtime, job, run, node = _continued_job(stack, (None, 0.125), (0.0625, 0.125))
    earlier, final = await runtime.budget_checkpoints(node)
    assert (earlier.cost, final.cost) == (0.375, 0.25)
    assert (earlier.unknown, final.unknown) == (True, True)
    assert earlier.receipts.receipts == {"intact": 0.0625, "earlier-delegation:retained": 0.0625}
    assert final.receipts.receipts == {f"final-delegation:{LEGACY_COST_ID}": 0.125, "final-delegation:retained": 0.125}
    assert (earlier.receipts.unknown, final.receipts.unknown) == (True, True)
    await stack.engine.ensure_run_budget(run)
    recovered = lookup_workflow_budget_binding(run.run_id)
    assert recovered is not None
    assert recovered.budget.total_spend_usd == pytest.approx(1.0)
    assert recovered.budget.child_admission_limit(recovered.scope_key).remaining_usd == 0

    claim = JobClaim("test-claim")
    _, usage, returned_claim = await agent_nodes._read_claimed_job(job, claim, runtime, run, node)
    assert returned_claim is claim
    assert {key: entry["cost_usd"] for key, _, entry in usage} == {
        "cut:earlier": 0.375,
        "cut:sub:earlier": 0.125,
        1: 0.25,
        "sub:final-delegation": 0.25,
    }
    assert all(entry["cost_unknown"] for _, _, entry in usage)
    await agent_nodes.write_turn_usage(stack.store, node, run.epoch, usage)
    await _assert_rebuild_blocks_admission(stack, run, node)
