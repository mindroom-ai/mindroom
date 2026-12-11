"""Budget checkpoints read retained job attempts and the spend in their conversation store."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mindroom.budgets.run_budget import lookup_workflow_budget_binding
from mindroom.constants import CONTINUED_RUNS_METADATA_KEY
from mindroom.delegation.background import DELEGATION_VETOED_KEY, child_snapshot
from mindroom.delegation.lifecycle import DelegationPendingError
from mindroom.delegation.state import SPENT_RUNS_KEY, SPENT_WORKFLOW_TURNS_KEY, child_scope
from mindroom.delegation.storage import open_child_storage
from mindroom.history.storage import new_scope_session
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import ProviderCall
from mindroom.session_storage.store import ConversationStore
from mindroom.tool_jobs.runtime import BackgroundJob, ToolJobRuntime
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.workflow_runs import agent_nodes
from mindroom.workflow_runs.agent_nodes import AgentRuntime
from mindroom.workflow_runs.models import DispatchHandle, WorkflowNode, WorkflowNodeState
from tests.support.sessions import persist_runs
from tests.tool_job_helpers import job_child, job_owner
from tests.workflow_helpers import workflow_stack

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from tests.workflow_helpers import WorkflowStack


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[WorkflowStack]:
    """A workflow store, with the helper identity available for reading agent checkpoints."""
    with workflow_stack(tmp_path, other_agents=("helper",)) as harness:
        yield harness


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
