"""Budget checkpoints read retained job attempts and the spend in their conversation store."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mindroom.budgets.run_budget import RunCostBudget
from mindroom.constants import CONTINUED_RUNS_METADATA_KEY
from mindroom.delegation.background import DELEGATION_VETOED_KEY, child_snapshot
from mindroom.delegation.state import SPENT_RUNS_KEY, SPENT_WORKFLOW_TURNS_KEY, child_scope
from mindroom.delegation.storage import open_child_storage
from mindroom.history.storage import new_scope_session
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import ProviderCall
from mindroom.tool_jobs.runtime import BackgroundJob, ToolJobRuntime
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.workflow_runs.agent_nodes import AgentRuntime
from mindroom.workflow_runs.models import DispatchHandle, WorkflowNode
from tests.support.sessions import persist_runs
from tests.tool_job_helpers import job_child, job_owner
from tests.workflow_helpers import workflow_stack

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
async def test_vetoed_continuation_keeps_predecessor_checkpoint_spend(tmp_path: Path) -> None:
    """A veto applies only to the new turn, not to the earlier billed work of the same job."""
    with workflow_stack(tmp_path, other_agents=("helper",)) as stack:
        context = stack.context
    owner = replace(job_owner(), agent_name="watcher")
    child = replace(job_child(), run_id="vetoed", child_agent_name="helper", caller_agent_name=owner.agent_name)
    identity = replace(owner, agent_name=child.child_agent_name, session_id=child.session_id)
    child.execution_identity = serialize_tool_execution_identity(identity)
    child.workflow_run_id, child.workflow_node_key, child.workflow_generation = "workflow", "@0", 1

    job = BackgroundJob(
        job_id="job",
        owner=owner,
        tool_name="continue_subagent",
        depth=0,
        kind="delegation",
        status="failed",
        adapter={
            DELEGATION_VETOED_KEY: True,
            "child": child_snapshot(child),
            SPENT_RUNS_KEY: ["stopped"],
            SPENT_WORKFLOW_TURNS_KEY: {"stopped": ["previous-delegation", 1.0]},
        },
    )
    node = WorkflowNode(
        run_id="workflow",
        key="@0",
        lane="main",
        kind="agent",
        idx=0,
        digest="digest",
        request={},
        attempt=2,
        handle=DispatchHandle("job", job.job_id, True),
    )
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
    stopped = replace(billed, run_id="stopped", provider_calls=[], metadata={CONTINUED_RUNS_METADATA_KEY: ["billed"]})
    vetoed = replace(billed, run_id=child.run_id, provider_calls=[replace(charge, cost_usd=0.9)])
    storage = open_child_storage(context.config, context.runtime_paths, identity)
    session = new_scope_session(session_id=child.session_id, scope=child_scope(child))
    persist_runs(storage, session, billed, stopped, vetoed)

    runtime = AgentRuntime(
        Mock(spec=ToolJobRuntime, retained_job=Mock(return_value=job)),
        context.config,
        context.runtime_paths,
    )
    (checkpoint,) = await runtime.budget_checkpoints(node)
    assert checkpoint.key == "previous-delegation"
    budget = RunCostBudget(1.0)
    checkpoint.restore(budget, None, None, set())
    assert budget.meter_snapshot().spent_usd == pytest.approx(0.4)
