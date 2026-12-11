"""Tests for what a workflow run cost: the usage ledger and its two sums, the whole run and the current attempt.

Level: engine harness (`WorkflowStack`) with the real job runtime and scripted agents on a priced model.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio

from mindroom.budgets.run_budget import current_run_cost_budget, lookup_workflow_budget_binding
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.delegation import continuation
from mindroom.delegation.background import delegation_child
from mindroom.delegation.execution import delegation_call_job
from mindroom.delegation.lifecycle import NodeAdmissionRefusal, running_child_id
from mindroom.delegation.state import SPENT_RUNS_KEY, SPENT_WORKFLOW_TURNS_KEY
from mindroom.llm.provider import TextDelta
from mindroom.providers.identity import model_identity
from mindroom.script_runs.models import ScriptRunState
from mindroom.session_storage.store import ConversationStore
from mindroom.workflow_runs import agent_nodes
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs.limits import run_usage
from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.store import SupersededAttemptError
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.tool_job_helpers import wait_for_status
from tests.workflow_helpers import (
    NodeFailed,
    WorkflowStack,
    assert_budget_facts,
    nested_start_turn,
    tool_args,
    usd_usage,
    workflow_stack,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.budgets.run_budget import RunCostBudget
    from mindroom.delegation.state import DelegationChild
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.tool_jobs.runtime import JobSpec
    from mindroom.workflow_runs.models import WorkflowRun


_PROMPT: dict[str, object] = {"prompt": "Look into it."}
# The model costs 1 USD per million input tokens, so a request of 100,000 tokens costs ten cents.
_PRICE = ModelPricing(input=1, output=2)


async def _opened(stack: WorkflowStack, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
    monkeypatch.setattr(agent_nodes, "RECHECK_SECONDS", 0.05)
    await stack.open_jobs()
    stack.script_agents(monkeypatch)
    await stack.start()
    yield stack
    await stack.close()


@pytest_asyncio.fixture
async def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """The harness with one started run whose agents run on a priced model; the owner may delegate to `helper`."""
    options = {"other_agents": ("helper",), "delegate_to": ("helper",), "pricing": _PRICE}
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=(), **options) as stack:
        async for opened in _opened(stack, monkeypatch):
            yield opened


@pytest_asyncio.fixture
async def unpriced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """The same harness on a model that has no price."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack:
        async for opened in _opened(stack, monkeypatch):
            yield opened


def _costs(stack: WorkflowStack) -> tuple[float, float, bool]:
    used = run_usage(stack.store, stack.run_id)
    return used["cost_usd"], used["attempt_cost_usd"], used["cost_unknown"]


def _ledger(stack: WorkflowStack) -> list[tuple[str, int, str]]:
    """Return the key, the generation and the turn of each entry of the run's ledger."""
    with closing(sqlite3.connect(stack.store.database_path)) as connection:
        rows = connection.execute(
            "SELECT key, generation, CAST(turn AS TEXT) FROM workflow_usage WHERE run_id = ? ORDER BY rowid",
            (stack.run_id,),
        ).fetchall()
    return [(key, generation, turn.partition(":")[0]) for key, generation, turn in rows]


@pytest.mark.asyncio
async def test_rerun_does_not_erase_what_the_first_generation_cost(stack: WorkflowStack) -> None:
    """A call that runs again is paid again, and the run still shows what its first generation cost."""
    stack.child_script(answer("first", usd_usage(0.40)), answer("second", usd_usage(0.10)))
    assert await stack.result("@0", "agent", _PROMPT) == "first"
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id, rerun=["n1"])

    assert await stack.result("@0", "agent", _PROMPT) == "second"

    assert _costs(stack) == (pytest.approx(0.50), pytest.approx(0.10), False)
    used = run_usage(stack.store, stack.run_id)
    assert (used["input_tokens"], used["output_tokens"], used["tool_calls"]) == (500_000, 0, 0)


@pytest.mark.asyncio
async def test_cache_hit_adds_nothing(stack: WorkflowStack) -> None:
    """A saved answer that a resume reuses costs nothing: the attempt's sum stays at zero and the run's as it was."""
    stack.child_script(answer("first", usd_usage(0.40)))
    assert await stack.result("@0", "agent", _PROMPT) == "first"
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)

    assert (await stack.submit("@0", "agent", _PROMPT)).cached

    assert _costs(stack) == (pytest.approx(0.40), 0.0, False)


@pytest.mark.asyncio
async def test_subagent_of_a_workflow_agent_is_counted_once(stack: WorkflowStack) -> None:
    """What an agent's own subagent cost is an entry beside the agent's own turn, so the run's sum holds it once."""
    delegated = tool_call("run_subagent", "c1", task="Help.", agent_name="helper")
    stack.child_script(calls(delegated, metrics=usd_usage(0.10)), answer("done", usd_usage(0.10)))
    stack.child_script(answer("helped", usd_usage(0.30)), agent="helper")

    assert await stack.result("@0", "agent", _PROMPT) == "done"

    # The agent's two requests and its subagent's one: 0.50, not the 0.80 that its rolled-up total would add to.
    assert _costs(stack) == (pytest.approx(0.50), pytest.approx(0.50), False)
    assert _ledger(stack) == [("@0", 1, "1"), ("@0", 1, "sub")]
    assert stack.store.usage_summary(stack.run_id).by_node["@0"]["cost_usd"] == pytest.approx(0.50)


@pytest.mark.asyncio
async def test_agent_on_an_unpriced_model_with_a_priced_subagent_is_a_lower_bound(stack: WorkflowStack) -> None:
    """What the subagent cost is known and what the agent itself cost is not: the sum says so, and is no zero."""
    delegated = tool_call("run_subagent", "c1", task="Help.", agent_name="helper")
    # A model the operator's configuration has no price for.
    stack.models["watcher"] = ScriptedModel([calls(delegated, metrics=usage(1_000, 0)), answer("done")])
    stack.child_script(answer("helped", usd_usage(0.30)), agent="helper")

    assert await stack.result("@0", "agent", _PROMPT) == "done"

    assert _costs(stack) == (pytest.approx(0.30), pytest.approx(0.30), True)


@pytest.mark.asyncio
async def test_zero_priced_agent_with_a_priced_subagent_is_exact_not_a_lower_bound(stack: WorkflowStack) -> None:
    """A zero-priced parent model with a priced subagent has an exact total cost, not an unknown lower bound (B13)."""
    free = ModelConfig(provider="openai", id="free-model", pricing=ModelPricing(input=0, output=0))
    stack.context.config.models["free"] = free
    delegated = tool_call("run_subagent", "c1", task="Help.", agent_name="helper")
    stack.models["watcher"] = ScriptedModel(
        [calls(delegated, metrics=usage(1_000, 0)), answer("done", usage(500, 0))],
        identity=model_identity(free),
    )
    stack.child_script(answer("helped", usd_usage(0.30)), agent="helper")

    assert await stack.result("@0", "agent", _PROMPT | {"model": "free"}) == "done"

    assert _costs(stack) == (pytest.approx(0.30), pytest.approx(0.30), False)


@pytest.mark.asyncio
async def test_priced_agent_with_a_subagent_on_an_unpriced_model_is_a_lower_bound(stack: WorkflowStack) -> None:
    """What the agent itself cost is known and what its subagent cost is not: the sum is no exact twenty cents."""
    delegated = tool_call("run_subagent", "c1", task="Help.", agent_name="helper")
    stack.child_script(calls(delegated, metrics=usd_usage(0.10)), answer("done", usd_usage(0.10)))
    stack.models["helper"] = ScriptedModel([answer("helped", usage(1_000, 0))])

    assert await stack.result("@0", "agent", _PROMPT) == "done"

    assert _costs(stack) == (pytest.approx(0.20), pytest.approx(0.20), True)
    assert _ledger(stack) == [("@0", 1, "1"), ("@0", 1, "sub")]


@pytest.mark.asyncio
async def test_total_with_a_priced_and_an_unpriced_subagent_is_a_lower_bound_and_a_refused_one_changes_nothing(
    stack: WorkflowStack,
) -> None:
    """One helper has a price and one has none: the sum holds the first and says it is no exact amount.

    A delegation that was refused before any child ran spent nothing, so the total of its agent stays exact. The
    reproducer of the second full review (Astra, verification of M4).
    """

    def help_from(call_id: str, agent: str) -> dict[str, object]:
        return tool_call("run_subagent", call_id, task="Read.", agent_name=agent)

    stack.child_script(answer("priced", usd_usage(0.30)), agent="helper")

    async def unprice_helper() -> None:
        stack.models["helper"] = ScriptedModel([answer("unpriced", usage(1_000, 0))])

    stack.child_script(
        calls(help_from("c1", "helper"), metrics=usd_usage(0.10)),
        [Await(unprice_helper), *calls(help_from("c2", "helper"), metrics=usd_usage(0.10))],
        answer("both", usd_usage(0.10)),
        calls(help_from("c3", "nobody"), metrics=usd_usage(0.10)),
        answer("declined", usd_usage(0.10)),
    )

    assert await stack.result("@0", "agent", _PROMPT) == "both"
    assert await stack.result("@1", "agent", {"prompt": "Ask somebody who is not there."}) == "declined"

    by_node = stack.store.usage_summary(stack.run_id).by_node
    assert (by_node["@0"]["cost_usd"], by_node["@0"]["cost_unknown"]) == (pytest.approx(0.60), True)
    assert (by_node["@1"]["cost_usd"], by_node["@1"]["cost_unknown"]) == (pytest.approx(0.20), False)


@pytest.mark.asyncio
async def test_job_that_completed_before_a_restart_is_no_cost_of_the_attempt_that_reads_it(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agent's turn ended in the first attempt and MindRoom stopped before its node was settled.

    The next attempt reads the saved answer and asks no model: the twenty cents are the run's, and none of them the
    second attempt's. The reproducer of the second full review (Sol Major 1).
    """
    stack.continues = lambda job: job.kind == "delegation"
    settling, settle = asyncio.Event(), agent_nodes.settle_agent
    first = stack.engine

    async def held(engine: object, *args: object, **kwargs: object) -> None:
        if engine is first:
            settling.set()
            await asyncio.Event().wait()
        await settle(engine, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(agent_nodes, "settle_agent", held)
    stack.child_script(answer("done", usd_usage(0.20)))
    await stack.submit("@0", "agent", _PROMPT)
    await asyncio.wait_for(settling.wait(), 5)
    await stack.until(lambda: stack.node_job("@0").status == "completed")

    await stack.restart()
    assert await stack.recover() == [stack.run_id]

    assert await stack.result("@0", "agent", _PROMPT) == "done"
    assert (stack.store.get_run(stack.run_id).attempt, _costs(stack)) == (2, (pytest.approx(0.20), 0.0, False))


@pytest.mark.asyncio
async def test_late_nested_usage_stays_with_the_invoking_attempt(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reconciliation after the parent replays must not move an already-completed nested job's spend."""
    parent = stack.store.get_run(stack.run_id)
    stack.continues = lambda job: job.kind == "delegation"
    stack.child_script(calls(nested_start_turn()))
    await stack.submit("@0", "agent", _PROMPT)
    inner = await stack.running_child_run(parent)

    first, settle = stack.engine, agent_nodes.settle_agent

    async def defer_settlement(
        engine: engine_module.WorkflowEngine,
        run: WorkflowRun,
        node: WorkflowNode,
        epoch: int,
        *,
        block: bool = True,
    ) -> None:
        if engine is first and node.run_id == inner.run_id:
            await asyncio.Event().wait()
        await settle(engine, run, node, epoch, block=block)

    monkeypatch.setattr(agent_nodes, "settle_agent", defer_settlement)
    stack.run_id = inner.run_id
    stack.child_script(answer("done", usd_usage(0.20)), agent="helper")
    await stack.submit("@0", "agent", _PROMPT | {"agent": "helper"})
    await wait_for_status(stack.jobs, stack.node_job("@0").job_id, "completed")
    assert _costs(stack) == (0.0, 0.0, False)

    await stack.restart()
    assert set(await stack.recover()) == {parent.run_id, inner.run_id}
    assert stack.store.get_run(parent.run_id).attempt == 2
    assert await stack.result("@0", "agent", _PROMPT | {"agent": "helper"}) == "done"
    assert _costs(stack) == (pytest.approx(0.20), 0.0, False)
    stack.run_id = parent.run_id
    assert _costs(stack) == (pytest.approx(0.20), 0.0, False)


@pytest.mark.asyncio
async def test_unpriced_model_marks_the_total_unknown(unpriced: WorkflowStack) -> None:
    """A turn on a model with no price counts its tokens and marks the cost as a lower bound."""
    unpriced.child_script(answer("hi", usage(11, 3)))

    assert await unpriced.result("@0", "agent", _PROMPT) == "hi"

    used = run_usage(unpriced.store, unpriced.run_id)
    assert (used["input_tokens"], used["output_tokens"]) == (11, 3)
    assert (used["cost_usd"], used["attempt_cost_usd"], used["cost_unknown"]) == (0.0, 0.0, True)


@pytest.mark.asyncio
async def test_get_workflow_shows_the_runs_cost_and_the_attempts(stack: WorkflowStack) -> None:
    """`workflow(action="get", ...)` reports both sums, so a resumed run shows what the resume itself cost."""
    stack.child_script(answer("first", usd_usage(0.40)), answer("more", usd_usage(0.10)))
    assert await stack.result("@0", "agent", _PROMPT) == "first"
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)
    assert await stack.result("@1", "agent", {"prompt": "And this."}) == "more"

    status = json.loads(await stack.call("workflow_read", action="get", run_id=stack.run_id, nodes="all"))

    shown = status["usage"]
    assert (shown["cost_usd"], shown["attempt_cost_usd"]) == (pytest.approx(0.50), pytest.approx(0.10))
    # Each call shows what it used itself.
    assert [node["usage"]["cost_usd"] for node in status["nodes"]] == [pytest.approx(0.40), pytest.approx(0.10)]


async def _read(stack: WorkflowStack, nodes: str = "active") -> dict[str, Any]:
    return json.loads(await stack.call("workflow_read", action="get", run_id=stack.run_id, nodes=nodes))


def _assert_breakdown_sums(status: dict[str, Any]) -> None:
    for dimension in ("by_phase", "by_model"):
        rows, used = status["breakdown"][dimension], status["usage"]
        assert sum(row["cost_usd"] for row in rows) == pytest.approx(used["cost_usd"])
        for field in ("input_tokens", "output_tokens", "tool_calls"):
            assert sum(row[field] for row in rows) == used[field]
        assert any(row["cost_unknown"] for row in rows) == used["cost_unknown"]


def _record_used_call(stack: WorkflowStack, i: int, *, unknown: bool = False, **fields: Any) -> None:  # noqa: ANN401
    run = stack.store.get_run(stack.run_id)
    node = WorkflowNode(
        run_id=run.run_id,
        key=f"@{i}",
        kind="agent",
        lane="",
        idx=i,
        digest="",
        request={},
        attempt=run.attempt,
        **({"state": WorkflowNodeState.COMPLETED, "label": f"Call {i}"} | fields),
    )
    stack.store.put_node(node, run.epoch)
    used: dict[str, object] = {
        "cost_usd": i / 10,
        "input_tokens": i,
        "output_tokens": i * 2,
        "tool_calls": i * 3,
        "cost_unknown": unknown,
    }
    stack.store.add_usage(run.run_id, node.key, 1, 1, run.attempt, used)


@pytest.mark.asyncio
async def test_get_cost_breakdown_is_independent_of_node_filter(stack: WorkflowStack) -> None:
    """The read groups all current calls and their ledger entries, including calls hidden by a nodes filter."""
    stamps = [
        ("2026-12-06T01:00:00+01:00", "2026-12-06T01:00:02+01:00"),
        ("2026-12-06T00:00:01Z", "2026-12-06T00:30:40.2Z"),
    ]
    for i, phase in enumerate(("Fix", "Fix", "Verify", "Verify", "Verify", None), 1):
        model = {"Fix": "sol@xhigh", "Verify": "astra"}.get(phase or "")
        start, end = stamps[i - 1] if i <= 2 else ("invalid", None)
        state = WorkflowNodeState.FAILED if i == 2 else WorkflowNodeState.COMPLETED
        _record_used_call(
            stack,
            i,
            phase=phase,
            links={"model": model} if model else {},
            state=state,
            started_at=start,
            ended_at=end,
        )

    all_nodes = await _read(stack, "all")
    breakdown = all_nodes["breakdown"]
    for mode, expected in (("active", []), ("failed", ["n2"])):
        status = await _read(stack, mode)
        assert [node["id"] for node in status["nodes"]] == expected
        assert status["breakdown"] == breakdown
    _assert_breakdown_sums(all_nodes)
    verify, unlabelled, fix = breakdown["by_phase"]
    assert (verify["phase"], verify["calls"], unlabelled["phase"], unlabelled["calls"]) == ("Verify", 3, None, 1)
    assert (fix["phase"], fix["calls"], fix["states"]) == ("Fix", 2, {"completed": 1, "failed": 1})
    assert fix["cost_usd"] == pytest.approx(0.3)
    assert (fix["input_tokens"], fix["output_tokens"], fix["tool_calls"], fix["cost_unknown"]) == (3, 6, 9, False)
    assert (fix["started_at"], fix["ended_at"], fix["duration_seconds"]) == (stamps[0][0], stamps[1][1], 1840.2)
    assert [(row["model"], row["calls"], row["cost_usd"]) for row in breakdown["by_model"]] == [
        ("astra", 3, pytest.approx(1.2)),
        (None, 1, 0.6),
        ("sol@xhigh", 2, pytest.approx(0.3)),
    ]
    top, failed = breakdown["top_nodes"], all_nodes["nodes"][1]
    assert [node["id"] for node in top] == ["n6", "n5", "n4", "n3", "n2"]
    metadata = {field: failed[field] for field in ("id", "label", "phase", "status", "duration_seconds")}
    assert top[-1] == metadata | failed["usage"] | {"model": "sol@xhigh"}


@pytest.mark.asyncio
@pytest.mark.parametrize("active", [WorkflowNodeState.QUEUED, WorkflowNodeState.RUNNING, WorkflowNodeState.WAITING])
async def test_breakdown_phase_stays_open_while_active(stack: WorkflowStack, active: WorkflowNodeState) -> None:
    """A settled call's end is not the phase end until even its last queued, running, or waiting sibling settles."""
    start, end = "2026-12-06T00:00:00Z", "2026-12-06T00:00:01Z"
    _record_used_call(stack, 1, phase="Fix", started_at=start, ended_at=end)
    _record_used_call(stack, 2, phase="Fix", state=active)
    [phase] = (await _read(stack))["breakdown"]["by_phase"]
    assert phase["states"] == {"completed": 1, active.value: 1}
    assert (phase["started_at"], phase["ended_at"], phase["duration_seconds"]) == (start, None, None)
    run = stack.store.get_run(stack.run_id)
    assert stack.store.settle_node(run.run_id, "@2", 1, run.epoch, state=WorkflowNodeState.CANCELLED)
    [phase] = (await _read(stack))["breakdown"]["by_phase"]
    assert phase["states"] == {"completed": 1, "cancelled": 1}
    assert phase["ended_at"] is not None
    assert phase["duration_seconds"] >= 1


@pytest.mark.asyncio
async def test_breakdown_phase_includes_nested_usage_and_timing(stack: WorkflowStack) -> None:
    """A current child inherits its parent's phase and keeps it open without counting as a call."""
    start, end = "2000-01-01T00:00:00Z", "2000-01-01T00:00:01Z"
    _record_used_call(stack, 1, phase="Research", started_at=start, ended_at=end)
    parent = stack.run_id
    child = stack.reserve(parent_run_id=parent, parent_node_key="@1", owner="nested:phase")
    await stack.engine.nest(child)
    await stack.engine.launch(child.run_id, stack.context)
    stack.child_script(answer("inside", usd_usage(0.30)))
    assert await stack.result("@0", "agent", _PROMPT) == "inside"
    stack.run_id = parent

    status = await _read(stack)
    _assert_breakdown_sums(status)
    [phase] = status["breakdown"]["by_phase"]
    assert (phase["phase"], phase["calls"], phase["states"], phase["cost_usd"]) == (
        "Research",
        1,
        {"completed": 1},
        0.4,
    )
    assert (phase["started_at"], phase["ended_at"], phase["duration_seconds"]) == (start, None, None)

    stack.run_id = child.run_id
    await stack.finish_attempt("nested report")
    stack.run_id = parent
    group = stack.store.get_node(parent, f"@1/{child.run_id}")
    assert group is not None
    [phase] = (await _read(stack))["breakdown"]["by_phase"]
    assert phase["ended_at"] == group.ended_at
    assert phase["duration_seconds"] > 1


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["parent-generation-link", "legacy-group"])
async def test_breakdown_phase_tracks_an_independent_nested_resume(stack: WorkflowStack, legacy: bool) -> None:
    """A child resumed with edited source still belongs to its original caller's phase, even without a generation stamp."""
    parent = stack.run_id
    start_child = tool_call("workflow_write", "c1", action="start", source="def main(args): return 'nested'")
    stack.child_script(
        calls(start_child, metrics=usd_usage(0)),
        answer("inside", usd_usage(0.30)),
        answer("outside", usd_usage(0)),
    )
    receipt = await stack.submit("@0", "agent", _PROMPT, {"phase": "Research"})
    await stack.until(lambda: [run.state for run in stack.store.child_runs(parent)] == [WorkflowRunState.RUNNING])
    [child] = stack.store.child_runs(parent)
    stack.run_id = child.run_id
    assert await stack.result("@0", "agent", _PROMPT) == "inside"
    await stack.finish_attempt("First child report")
    stack.run_id = parent
    assert (await stack.settled(receipt)).result == "outside"
    group_key = f"@0/{child.run_id}"
    if legacy:
        epoch = stack.store.get_run(parent).epoch
        assert stack.store.update_node(parent, group_key, 1, epoch, links={"child_run_id": child.run_id})
    await stack.finish_attempt("Parent report")

    caller = stack.store.get_node(parent, "@0")
    assert caller is not None
    assert caller.generation == 1
    start = caller.started_at
    assert start is not None
    group = stack.store.get_node(parent, group_key)
    assert group is not None
    assert group.state is WorkflowNodeState.COMPLETED
    assert group.ended_at is not None

    edited = "def main(args): return 'edited nested'"
    await stack.call("workflow_write", action="resume", run_id=child.run_id, source=edited)
    await stack.until(lambda: stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING)
    assert stack.store.get_run(child.run_id).source == edited
    assert stack.store.get_node(parent, group_key) == group
    assert stack.store.get_node(parent, "@0") == caller
    active = await _read(stack)
    _assert_breakdown_sums(active)
    [phase] = active["breakdown"]["by_phase"]
    assert (phase["phase"], phase["cost_usd"], phase["started_at"], phase["ended_at"], phase["duration_seconds"]) == (
        "Research",
        0.30,
        start,
        None,
        None,
    )

    stack.run_id = child.run_id
    await stack.finish_attempt("Second child report")
    stack.run_id = parent
    assert stack.store.get_node(parent, group_key) == group
    finished = stack.store.get_run(child.run_id).finished_at
    assert finished is not None
    assert datetime.fromisoformat(finished) > datetime.fromisoformat(group.ended_at)
    [phase] = (await _read(stack))["breakdown"]["by_phase"]
    assert (phase["phase"], phase["cost_usd"], phase["ended_at"]) == ("Research", 0.30, finished)
    assert phase["duration_seconds"] == round(
        (datetime.fromisoformat(finished) - datetime.fromisoformat(start)).total_seconds(),
        3,
    )


@pytest.mark.asyncio
async def test_breakdown_keeps_nested_and_stale_usage_after_edited_resume(stack: WorkflowStack) -> None:
    """Nested spend moves to earlier attempts when its group disappears, without merging with a real phase of that name."""
    parent = stack.run_id
    start = tool_call("workflow_write", "c1", action="start", source="def main(args): return 'nested'")
    stack.child_script(
        calls(start, metrics=usage(100_000, 3)),
        answer("inside", usage(300_000, 7)),
        answer("outside", usd_usage(0.10)),
        answer("resumed", usd_usage(0.05)),
    )
    receipt = await stack.submit("@0", "agent", _PROMPT, {"phase": "Original"})
    await stack.until(lambda: [run.state for run in stack.store.child_runs(parent)] == [WorkflowRunState.RUNNING])
    [child] = stack.store.child_runs(parent)
    stack.run_id = child.run_id
    assert await stack.result("@0", "agent", _PROMPT) == "inside"
    await stack.finish_attempt("nested report")
    stack.run_id = parent
    assert (await stack.settled(receipt)).result == "outside"
    before = await _read(stack)
    _assert_breakdown_sums(before)
    [original] = before["breakdown"]["by_phase"]
    assert (original["phase"], original["calls"], original["cost_usd"]) == ("Original", 1, pytest.approx(0.500020))

    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(parent, source="def main(args): return 'edited'")
    assert await stack.result("@1", "agent", _PROMPT, {"phase": "earlier attempts"}) == "resumed"
    await stack.finish_attempt("edited report")
    after = await _read(stack)
    _assert_breakdown_sums(after)
    [stale, current] = after["breakdown"]["by_phase"]
    assert stale["phase"] == current["phase"] == "earlier attempts"
    assert (stale["calls"], current["calls"]) == (0, 1)
    assert (stale["states"], stale["started_at"], stale["ended_at"], stale["duration_seconds"]) == (
        {},
        None,
        None,
        None,
    )
    assert stale["cost_usd"] == pytest.approx(before["usage"]["cost_usd"])
    assert [(row["model"], row["calls"]) for row in after["breakdown"]["by_model"]] == [
        ("nested", 1),
        ("earlier attempts", 0),
        ("default", 1),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["parent-generation-link", "legacy-group"])
@pytest.mark.parametrize("fan_out", [False, True], ids=["call-replacement", "fan-out-replacement"])
async def test_breakdown_keeps_visible_child_out_of_replacement_phase(
    stack: WorkflowStack,
    legacy: bool,
    fan_out: bool,
) -> None:
    """An edited attempt can leave an old nested group visible under a replacement call or fan-out."""
    parent = stack.run_id
    start = tool_call("workflow_write", "c1", action="start", source="def main(args): return args", args={"n": 1})
    stack.child_script(
        calls(start, metrics=usd_usage(0)),
        answer("inside", usd_usage(0.30)),
        answer("outside", usd_usage(0)),
    )
    receipt = await stack.submit("@0", "agent", _PROMPT, {"phase": "Research"})
    await stack.until(lambda: [run.state for run in stack.store.child_runs(parent)] == [WorkflowRunState.RUNNING])
    [child] = stack.store.child_runs(parent)
    stack.run_id = child.run_id
    assert await stack.result("@0", "agent", _PROMPT) == "inside"
    await stack.finish_attempt("nested report")
    stack.run_id = parent
    assert (await stack.settled(receipt)).result == "outside"

    group_key = f"@0/{child.run_id}"
    group = stack.store.get_node(parent, group_key)
    assert group is not None
    assert group.links["parent_generation"] == "1"
    if legacy:
        epoch = stack.store.get_run(parent).epoch
        assert stack.store.update_node(parent, group.key, group.generation, epoch, links={"child_run_id": child.run_id})
    [research] = (await _read(stack))["breakdown"]["by_phase"]
    assert (research["phase"], research["cost_usd"]) == ("Research", 0.30)

    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(parent, source="def main(args): return 'edited'")
    verify_key = "@0"
    if fan_out:
        await stack.result("@0", "group", {"op": "parallel"}, {"members": ["/0:p0"]})
        verify_key = "/0:p0@0"
    verify_tool = tool_args("counter", "append", line="verify")
    assert await stack.result(verify_key, "tool", verify_tool, {"phase": "Verify"}) == "appended"
    await stack.end_attempt(ScriptRunState.FAILED)

    replacement = stack.store.get_node(parent, "@0")
    assert replacement is not None
    assert (replacement.kind, replacement.generation) == ("group" if fan_out else "tool", 2)
    assert group.started_at is not None
    assert replacement.started_at is not None
    # The old unstamped group predates the replacement, as it would after a real edited resume.
    assert datetime.fromisoformat(group.started_at) < datetime.fromisoformat(replacement.started_at)
    status = await _read(stack, "all")
    assert any(node["kind"] == "group" and node["links"]["child_run_id"] == child.run_id for node in status["nodes"])
    _assert_breakdown_sums(status)
    breakdown = status["breakdown"]
    phases = {row["phase"]: row for row in breakdown["by_phase"]}
    assert phases.keys() == {"Verify", "earlier attempts"}
    verify, earlier = phases["Verify"], phases["earlier attempts"]
    assert (verify["calls"], verify["cost_usd"]) == (1, 0.0)
    [verify_call] = [node for node in status["nodes"] if node["kind"] == "tool"]
    assert verify_call["ended_at"] is not None
    assert (verify["started_at"], verify["ended_at"]) == (verify_call["started_at"], verify_call["ended_at"])
    assert (earlier["calls"], earlier["cost_usd"], earlier["started_at"], earlier["ended_at"]) == (0, 0.30, None, None)
    [nested] = [row for row in breakdown["by_model"] if row["model"] == "nested"]
    assert (nested["calls"], nested["cost_usd"]) == (1, 0.30)


@pytest.mark.asyncio
async def test_breakdown_counts_ask_turns_but_not_spawn_session_as_model_calls(stack: WorkflowStack) -> None:
    """A session's model link is display metadata; only its turns count as model calls."""
    stack.child_script(answer("first", usd_usage(0.10)), answer("second", usd_usage(0.20)))
    await stack.result("@0", "session", {"name": "dev"})
    assert (await _read(stack))["breakdown"]["by_model"] == []
    assert await stack.result("@1", "turn", {"session": "@0", "turn": 1, "message": "Step one"}) == "first"
    assert await stack.result("@2", "turn", {"session": "@0", "turn": 2, "message": "Step two"}) == "second"

    session = stack.store.get_node(stack.run_id, "@0")
    assert session is not None
    assert session.links["model"] == "default"
    status = await _read(stack)
    _assert_breakdown_sums(status)
    [model] = status["breakdown"]["by_model"]
    assert (model["model"], model["calls"], model["cost_usd"]) == ("default", 2, pytest.approx(0.30))


@pytest.mark.asyncio
async def test_breakdown_keeps_old_generation_spend_out_of_replacement_model(stack: WorkflowStack) -> None:
    """Rerunning on a new model does not charge it for the previous model or inherit its unknown cost."""
    second = ModelConfig(provider="openai", id="replacement", pricing=_PRICE)
    stack.context.config.models["second"] = second
    delegated = tool_call("run_subagent", "c1", task="Help.", agent_name="helper")
    stack.child_script(calls(delegated, metrics=usd_usage(0.30)), answer("first", usd_usage(0.10)))
    stack.models["helper"] = ScriptedModel([answer("helped", usage(1_000, 0))])
    assert await stack.result("@0", "agent", _PROMPT, {"phase": "Review"}) == "first"
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id, rerun=["n1"])
    stack.models["watcher"] = ScriptedModel([answer("second", usd_usage(0.10))], identity=model_identity(second))
    assert await stack.result("@0", "agent", _PROMPT | {"model": "second"}, {"phase": "Review"}) == "second"

    status = await _read(stack, "all")
    used = status["usage"]
    assert (used["cost_usd"], used["attempt_cost_usd"], used["cost_unknown"]) == (0.5, 0.1, True)
    _assert_breakdown_sums(status)
    breakdown = status["breakdown"]
    for dimension, name in (("phase", "Review"), ("model", "second")):
        past, current = breakdown[f"by_{dimension}"]
        assert (past[dimension], past["calls"], past["cost_usd"], past["cost_unknown"]) == (
            "earlier attempts",
            0,
            0.4,
            True,
        )
        assert (current[dimension], current["calls"], current["cost_usd"], current["cost_unknown"]) == (
            name,
            1,
            0.1,
            False,
        )
    [top] = breakdown["top_nodes"]
    assert (top["model"], top["cost_usd"], top["cost_unknown"]) == ("second", 0.1, False)
    [node] = status["nodes"]
    assert node["generation"] == 2
    assert (node["usage"]["cost_usd"], node["usage"]["cost_unknown"]) == (0.1, False)


@pytest.mark.asyncio
async def test_get_omits_usage_on_tool_that_replaced_an_agent(stack: WorkflowStack) -> None:
    """A tool at the same key has no usage of its own, but the run still accounts for the agent's spend."""
    stack.child_script(answer("first", usd_usage(0.40)))
    assert await stack.result("@0", "agent", _PROMPT, {"phase": "Research"}) == "first"
    [agent] = (await _read(stack, "all"))["nodes"]
    assert (agent["kind"], agent["generation"], agent["usage"]["cost_usd"]) == ("agent", 1, 0.4)
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id, source="def main(args): return 'edited'")
    verify_tool = tool_args("counter", "append", line="verify")
    assert await stack.result("@0", "tool", verify_tool, {"phase": "Verify"}) == "appended"

    status = await _read(stack, "all")
    used = status["usage"]
    assert (used["cost_usd"], used["attempt_cost_usd"], used["cost_unknown"]) == (0.4, 0.0, False)
    _assert_breakdown_sums(status)
    breakdown = status["breakdown"]
    past, current = breakdown["by_phase"]
    assert (past["phase"], past["calls"], past["cost_usd"]) == ("earlier attempts", 0, 0.4)
    assert (current["phase"], current["calls"], current["cost_usd"]) == ("Verify", 1, 0.0)
    [model] = breakdown["by_model"]
    assert (model["model"], model["calls"], model["cost_usd"]) == ("earlier attempts", 0, 0.4)
    assert breakdown["top_nodes"] == []
    [node] = status["nodes"]
    assert (node["kind"], node["generation"]) == ("tool", 2)
    assert "usage" not in node


@pytest.mark.asyncio
async def test_breakdown_redacts_names_without_merging_shared_prefixes(stack: WorkflowStack) -> None:
    """Displayed names are safe and bounded, but only identical full names share a bucket."""
    names = [f"https://user:sample-{field}-secret@example.test/{field}" for field in ("phase", "model", "label")]
    phase, model, label = names
    _record_used_call(stack, 3, phase=phase, links={"model": model}, label=label)
    prefix = "x" * 80
    for i in (1, 2):
        name = f"{prefix}{i}"
        _record_used_call(stack, i, phase=name, links={"model": name})

    status = await _read(stack)
    _assert_breakdown_sums(status)
    breakdown = status["breakdown"]
    for dimension in ("phase", "model"):
        masked, first, second = breakdown[f"by_{dimension}"]
        assert masked[dimension] == f"https://***@example.test/{dimension}"
        assert first[dimension] == second[dimension]
        assert len(first[dimension]) == 80
        assert (first["calls"], second["calls"], first["cost_usd"], second["cost_usd"]) == (1, 1, 0.2, 0.1)
    top = breakdown["top_nodes"][0]
    assert [top[field] for field in ("phase", "model", "label")] == [
        f"https://***@example.test/{field}" for field in ("phase", "model", "label")
    ]
    assert "-secret" not in json.dumps(breakdown)


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", [(1, 2), (2, 1)])
@pytest.mark.parametrize("nested", [False, True])
async def test_breakdown_cost_sum_is_order_independent(
    stack: WorkflowStack,
    tail: tuple[int, int],
    nested: bool,
) -> None:
    """Both the ledger and the parent roll-up may see costs in an order that ordinary addition rounds upward."""
    parent = stack.run_id
    _record_used_call(stack, 3, phase="Review", links={"model": "default"})
    for i in tail:
        if nested:
            child = stack.reserve(parent_run_id=parent, parent_node_key="@3", owner=f"nested:usage-{i}")
            await stack.engine.nest(child)
        _record_used_call(stack, i, phase="Review", links={"model": "default"})
        stack.run_id = parent
    status = await _read(stack)
    _assert_breakdown_sums(status)
    [phase] = status["breakdown"]["by_phase"]
    assert status["usage"]["cost_usd"] == status["usage"]["attempt_cost_usd"] == phase["cost_usd"] == 0.6


@pytest.mark.asyncio
async def test_breakdown_folds_overflow_and_clips_names(stack: WorkflowStack) -> None:
    """The 21st and later buckets become `other`, separate from any real name of that spelling."""
    for i in range(1, 23):
        name = "other" if i == 22 else f"{i:02}" + "x" * 100
        _record_used_call(stack, i, phase=name, label=name * 30, links={"model": name}, unknown=(i == 1))
    status = await _read(stack)
    _assert_breakdown_sums(status)
    for dimension in ("phase", "model"):
        first, second, *middle, other = status["breakdown"][f"by_{dimension}"]
        assert len(middle) == 18
        assert first[dimension] == other[dimension] == "other"
        assert second[dimension].startswith("21x")
        assert len(second[dimension]) == 80
        assert (other["calls"], other["cost_usd"]) == (2, pytest.approx(0.3))
        assert other["cost_unknown"] is True
    phase_other = status["breakdown"]["by_phase"][-1]
    assert (phase_other["states"], phase_other["duration_seconds"]) == ({"completed": 2}, None)
    _, second_node, *_ = status["breakdown"]["top_nodes"]
    assert len(second_node["label"]) == len(second_node["phase"]) == len(second_node["model"]) == 80


@pytest.mark.asyncio
async def test_empty_run_breakdown(stack: WorkflowStack) -> None:
    """A run that has not made calls or consumed usage has no synthetic rows."""
    assert (await _read(stack))["breakdown"] == {"by_phase": [], "by_model": [], "top_nodes": []}


@pytest.mark.asyncio
async def test_failed_turn_without_a_model_request_writes_no_phantom_usage_row(stack: WorkflowStack) -> None:
    """An attempt-1 turn that ended before any model request ran leaves no null-cost ledger row when attempt 2 runs it."""
    stack.continues = lambda job: job.kind == "delegation"

    async def boom() -> None:
        msg = "connection closed during shutdown"
        raise RuntimeError(msg)

    stack.child_script([Await(boom), *answer("never")])
    await stack.submit("@0", "agent", _PROMPT)
    await wait_for_status(stack.jobs, stack.node_job("@0").job_id, "failed")

    await stack.restart()
    stack.child_script(answer("second try", usd_usage(0.20)))
    assert await stack.recover() == [stack.run_id]
    assert await stack.result("@0", "agent", _PROMPT) == "second try"

    assert _ledger(stack) == [("@0", 2, "1")]
    assert _costs(stack) == (pytest.approx(0.20), pytest.approx(0.20), False)


@pytest.mark.asyncio
async def test_completed_turn_around_restart_stays_generation_one_with_one_ledger_row(stack: WorkflowStack) -> None:
    """A job that completed in attempt 1 before settlement keeps generation 1 and one attempt-1 ledger row on replay."""
    stack.continues = lambda job: job.kind == "delegation"
    gate = asyncio.Event()
    stack.child_script([Await(gate.wait), *answer("done", usd_usage(0.20))])
    await stack.submit("@0", "agent", _PROMPT)
    await stack.engine.close()
    gate.set()
    job_id = stack.node_job("@0").job_id
    await wait_for_status(stack.jobs, job_id, "completed")
    # Even if attempt 1 wrote usage before crashing ahead of settle_node, attempt 2 stays idempotent.
    stack.store.add_usage(
        stack.run_id,
        "@0",
        1,
        1,
        1,
        {"input_tokens": 200_000, "output_tokens": 0, "tool_calls": 0, "cost_usd": 0.20},
    )

    await stack.restart()
    assert await stack.recover() == [stack.run_id]
    assert await stack.result("@0", "agent", _PROMPT) == "done"

    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert (node.state, node.generation) == (WorkflowNodeState.COMPLETED, 1)
    assert _ledger(stack) == [("@0", 1, "1")]
    assert _costs(stack) == (pytest.approx(0.20), 0.0, False)
    # A superseded epoch cannot append stale usage for a run that has moved on.
    with pytest.raises(SupersededAttemptError):
        stack.store.add_usage(stack.run_id, "@0", 2, 1, 1, {"cost_usd": 0.10}, epoch=0)
    assert _ledger(stack) == [("@0", 1, "1")]


@pytest.mark.asyncio
async def test_failed_unmetered_turn_after_a_tool_call_keeps_its_call_and_unknown_cost(
    unpriced: WorkflowStack,
) -> None:
    """An unpriced turn that answered with a tool call and no tokens before failing keeps its row and unknown cost."""

    async def boom() -> None:
        msg = "second request failed"
        raise RuntimeError(msg)

    unpriced.child_script(calls(tool_call("append", "c1", line="a")), [Await(boom), *answer("never")])

    with pytest.raises(NodeFailed) as stopped:
        await unpriced.result("@0", "agent", _PROMPT)

    assert (stopped.value.kind, unpriced.counting_tool.lines) == ("indeterminate", ["a"])
    assert _ledger(unpriced) == [("@0", 1, "1")]
    used = run_usage(unpriced.store, unpriced.run_id)
    assert (used["tool_calls"], used["cost_usd"], used["cost_unknown"]) == (1, 0.0, True)


@pytest.mark.asyncio
async def test_cut_short_stream_with_output_and_no_usage_report_keeps_cost_unknown(stack: WorkflowStack) -> None:
    """A turn interrupted after streaming text and before usage reporting stays unknown instead of pricing at zero."""
    stack.continues = lambda job: job.kind == "delegation"
    streamed = asyncio.Event()

    async def hold() -> None:
        streamed.set()
        await asyncio.Event().wait()

    stack.child_script([TextDelta("partial output"), Await(hold), *answer("never")])
    await stack.submit("@0", "agent", _PROMPT)
    await asyncio.wait_for(streamed.wait(), 5)

    await stack.restart()
    assert await stack.recover() == [stack.run_id]
    stack.child_script(answer("continued", usd_usage(0.20)))
    await stack.continue_agents()
    assert await stack.result("@0", "agent", _PROMPT) == "continued"

    assert _costs(stack) == (pytest.approx(0.20), pytest.approx(0.20), True)
    assert stack.store.usage_summary(stack.run_id).turn_costs == [pytest.approx(0.20)]


@pytest.mark.asyncio
@pytest.mark.parametrize("unreadable", [False, True], ids=["readable", "store-locked"])
async def test_continuation_with_no_cut_usage_keeps_current_attempt_cost(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    unreadable: bool,
) -> None:
    """A turn interrupted before any output or usage still bills its priced continuation to the current attempt."""
    stack.continues = lambda job: job.kind == "delegation"
    started = asyncio.Event()

    async def hold() -> None:
        started.set()
        await asyncio.Event().wait()

    stack.child_script([Await(hold), *answer("never")])
    await stack.submit("@0", "agent", _PROMPT)
    await asyncio.wait_for(started.wait(), 5)

    await stack.restart()
    assert await stack.recover() == [stack.run_id]
    assert stack.store.get_run(stack.run_id).attempt == 2
    stack.child_script(answer("continued", usd_usage(0.20)))
    await stack.continue_agents()
    await stack.until(lambda: stack.node_job("@0").status == "completed")
    if unreadable:

        async def locked(*_args: object, **_kwargs: object) -> None:
            msg = "database is locked"
            raise sqlite3.OperationalError(msg)

        monkeypatch.setattr(agent_nodes, "read_child_run", locked)
        with pytest.raises(NodeFailed, match="database is locked"):
            await stack.result("@0", "agent", _PROMPT)
        job = stack.node_job("@0")
        waited = await stack.jobs.wait(job.job_id, owner=stack.context.execution_identity, depth=0)
        assert waited.claim is not None
        assert not waited.job.consumed
        await stack.jobs.release_wait(job.job_id, waited.claim)
    else:
        assert await stack.result("@0", "agent", _PROMPT) == "continued"

    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert node.generation == 1
    # An unread predecessor gets an unpriced entry, not any of the continuation's known spend.
    cut = [("@0", 1, "cut")] if unreadable else []
    assert _ledger(stack) == [*cut, ("@0", 1, "1")]
    assert _costs(stack) == (pytest.approx(0.20), pytest.approx(0.20), unreadable)


@pytest.mark.asyncio
async def test_nested_reopen_keeps_settled_spend_in_live_parent_ledger_once(stack: WorkflowStack) -> None:
    """Reopening an already charged subtree keeps both the parent cap and the child's cumulative cap."""
    parent = stack.store.get_run(stack.run_id)
    stack.store.update_run(parent.run_id, parent.epoch, max_cost_usd=1.0)
    await stack.engine.ensure_run_budget(parent)
    binding = lookup_workflow_budget_binding(parent.run_id)
    assert binding is not None
    stack.child_script(answer("initial", usd_usage(0.60)), answer("resumed", usd_usage(0.15)))

    source = "def main(args): return 'nested'"
    nested = tool_args("workflow", "workflow_write", action="start", source=source, max_cost_usd=0.85)
    start = await stack.submit("@0", "tool", nested)
    child = await stack.running_child_run(parent)
    stack.run_id = child.run_id
    assert await stack.result("@0", "agent", _PROMPT) == "initial"
    await stack.finish_attempt(result="first report")
    stack.run_id = parent.run_id
    assert (await stack.settled(start)).state == "completed"
    assert binding.budget.total_spend_usd == pytest.approx(0.60)

    resume = tool_args("workflow", "workflow_write", action="resume", run_id=child.run_id, rerun=["n1"])
    first_resume = await stack.submit("@1", "tool", resume)
    await stack.until(lambda: stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING)
    reopened = lookup_workflow_budget_binding(child.run_id)
    assert reopened is not None
    assert reopened.budget is binding.budget
    assert binding.budget.total_spend_usd == pytest.approx(0.60)
    assert binding.budget.remaining_for_child(binding.scope_key) == pytest.approx(0.40)
    assert binding.budget.remaining_for_child(reopened.scope_key) == pytest.approx(0.25)

    stack.run_id = child.run_id
    assert await stack.result("@0", "agent", _PROMPT) == "resumed"
    await stack.finish_attempt(result="second report")
    assert binding.budget.total_spend_usd == run_usage(stack.store, parent.run_id)["cost_usd"] == pytest.approx(0.75)

    stack.run_id = parent.run_id
    assert (await stack.settled(first_resume)).state == "completed"
    await stack.submit("@2", "tool", resume)
    await stack.until(lambda: stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING)
    reopened = lookup_workflow_budget_binding(child.run_id)
    assert reopened is not None
    assert reopened.budget is binding.budget
    assert binding.budget.total_spend_usd == pytest.approx(0.75)
    headroom = binding.budget.remaining_for_child(reopened.scope_key)

    stack.run_id = child.run_id
    model = stack.child_script(
        calls(tool_call("text", "inspect", size=1), metrics=usd_usage(0.12)),
        answer("Must not start"),
    )
    await stack.settled(await stack.submit("@0", "agent", _PROMPT))
    assert (headroom, len(model.requests)) == (pytest.approx(0.10), 1)
    assert binding.budget.total_spend_usd == pytest.approx(0.87)


@pytest.mark.asyncio
async def test_cold_nested_scope_binds_outer_cap_and_counts_terminal_descendant_once(stack: WorkflowStack) -> None:
    """Recover an inner agent first; its parent and the parent's ended workflow contribute to the same cap."""
    parent = stack.store.get_run(stack.run_id)
    stack.store.update_run(parent.run_id, parent.epoch, max_cost_usd=1.0)
    stack.continues = lambda job: job.kind == "delegation"
    source = "def main(args):\n    return 'done'\n"
    nested = tool_args("workflow", "workflow_write", action="start", source=source)
    stack.child_script(answer("outer", usd_usage(0.10)), answer("terminal nested", usd_usage(0.25)))
    assert await stack.result("@0", "agent", _PROMPT) == "outer"
    await stack.submit("@1", "tool", nested)
    first = await stack.running_child_run(parent)
    stack.run_id = first.run_id
    assert await stack.result("@0", "agent", _PROMPT) == "terminal nested"
    await stack.finish_attempt(result="finished")
    stack.run_id = parent.run_id
    await stack.submit("@2", "tool", nested)
    await stack.until(lambda: len(stack.store.child_runs(parent.run_id)) == 2)
    [inner] = [r for r in stack.store.child_runs(parent.run_id) if r.run_id != first.run_id]
    await stack.until(lambda: stack.store.get_run(inner.run_id).state is WorkflowRunState.RUNNING)
    stack.run_id = inner.run_id
    stack.counting_tool.after_effect = asyncio.Event().wait
    stack.child_script(calls(tool_call("append", "charged", line="inner"), metrics=usd_usage(0.70)))
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: stack.counting_tool.lines == ["inner"])
    await stack.kill()
    continued = stack.child_script(answer("must not continue"))
    await stack.continue_agents()
    stop = stack.store.get_run(inner.run_id).budget_stop
    assert_budget_facts(stop, 1.05, 1.0)
    outer_binding = lookup_workflow_budget_binding(parent.run_id)
    inner_binding = lookup_workflow_budget_binding(inner.run_id)
    assert outer_binding is not None
    assert inner_binding is not None
    assert outer_binding.budget is inner_binding.budget
    assert not continued.requests
    assert run_usage(stack.store, parent.run_id)["cost_usd"] == pytest.approx(0.35)


@pytest.mark.asyncio
@pytest.mark.parametrize("inner_spend", [0.70, 0.30], ids=["exhausted", "headroom"])
async def test_cold_nested_workflow_recovers_uncapped_parents_private_invoker_ledger(
    stack: WorkflowStack,
    inner_spend: float,
) -> None:
    """The nested workflow still shares the invoker's cap before either script recovers."""
    parent = stack.store.get_run(stack.run_id)
    assert parent.max_cost_usd is None
    stack.continues = lambda job: job.kind == "delegation"
    nested = nested_start_turn(source="def main(args): return 'done'")
    stack.child_script(calls(nested, metrics=usd_usage(0.35)))
    await stack.submit("@0", "agent", _PROMPT | {"max_cost_usd": 1.0})
    inner = await stack.running_child_run(parent)
    assert inner.max_cost_usd is None
    invoker = stack.store.budget_caller(inner)
    assert invoker is not None
    assert invoker[1] is not None
    stack.run_id = inner.run_id
    stack.counting_tool.after_effect = asyncio.Event().wait
    stack.child_script(
        calls(tool_call("append", "charged", line="inner"), metrics=usd_usage(inner_spend)),
        agent="helper",
    )
    await stack.submit("@0", "agent", _PROMPT | {"agent": "helper"})
    await stack.until(lambda: stack.counting_tool.lines == ["inner"])
    inner_job = stack.node_job("@0").job_id
    stack.run_id = parent.run_id
    outer_job = stack.node_job("@0").job_id
    await stack.kill()

    budgets: dict[str, RunCostBudget | None] = {}

    async def capture(agent: str) -> None:
        budgets[agent] = current_run_cost_budget()

    outer = stack.child_script([Await(lambda: capture("watcher")), *answer("outer recovery", usd_usage(0.20))])
    nested = stack.child_script(
        [Await(lambda: capture("helper")), *answer("inner recovery", usd_usage(0.15))],
        agent="helper",
    )
    if inner_spend == 0.30:
        await stack.engine.ensure_run_budget(inner)  # Exercise the opposite order, reusing an existing private ledger.
    await stack.continue_agents()
    assert lookup_workflow_budget_binding(parent.run_id) is None
    assert (binding := lookup_workflow_budget_binding(inner.run_id)) is not None
    assert binding.parent_child_id == invoker[1]
    if inner_spend == 0.70:
        assert not outer.requests
        assert not nested.requests
        for run in (parent, inner):
            assert_budget_facts(stack.store.get_run(run.run_id).budget_stop, 1.05, 1.0)
    else:
        for job_id in (outer_job, inner_job):
            await stack.until(lambda job_id=job_id: stack.jobs.retained_job(job_id).status == "completed")
        assert budgets == {"watcher": binding.budget, "helper": binding.budget}
        assert binding.budget.total_spend_usd == pytest.approx(1.0)
        next_node = WorkflowNode(
            run_id=inner.run_id,
            key="@1",
            kind="agent",
            lane="",
            idx=1,
            digest="next",
            attempt=inner.attempt,
            request=_PROMPT | {"agent": "helper"},
            state=WorkflowNodeState.RUNNING,
        )
        refused = await stack.engine.admit_node_turn(inner.run_id, next_node.key, 1, new_node=next_node)
        assert isinstance(refused, NodeAdmissionRefusal)
        assert refused.limit is not None
        assert refused.limit.remaining_usd == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_cap", [2.0, None], ids=["shared", "private"])
async def test_interrupted_invoker_cannot_continue_over_its_node_cap(
    stack: WorkflowStack,
    workflow_cap: float | None,
) -> None:
    """Continuation must charge nested spend before giving the next delegation a fresh cap."""
    parent = stack.store.get_run(stack.run_id)
    stack.store.update_run(parent.run_id, parent.epoch, max_cost_usd=workflow_cap)
    stack.continues = lambda job: job.kind == "delegation"
    nested = nested_start_turn()
    stack.counting_tool.after_effect = asyncio.Event().wait
    stack.child_script(
        calls(nested, metrics=usd_usage(0.05)),
        answer("inside", usd_usage(0.35)),
        calls(tool_call("append", "write", line="before restart"), metrics=usd_usage(0.65)),
    )
    await stack.submit("@0", "agent", _PROMPT | {"max_cost_usd": 1.0})
    inner = await stack.running_child_run(parent)
    stack.run_id = inner.run_id
    assert await stack.result("@0", "agent", _PROMPT) == "inside"
    await stack.finish_attempt(result="nested report")
    stack.run_id = parent.run_id
    await stack.until(lambda: stack.counting_tool.lines == ["before restart"])
    await stack.kill()

    forbidden = stack.child_script(answer("should not continue"))
    await stack.continue_agents()
    assert not forbidden.requests
    assert stack.node_job("@0").status in {"interrupted", "failed", "cancelled"}
    stop = stack.store.get_run(parent.run_id).budget_stop
    assert_budget_facts(stop, 1.05, 1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_cap", [2.0, None], ids=["shared", "private"])
async def test_live_nested_spend_reduces_the_restart_continuations_allowance(
    stack: WorkflowStack,
    workflow_cap: float | None,
) -> None:
    """Live spend under a predecessor must still fence the continuation after its first request."""
    parent = stack.store.get_run(stack.run_id)
    stack.store.update_run(parent.run_id, parent.epoch, max_cost_usd=workflow_cap)
    stack.continues = lambda job: job.kind == "delegation"
    stack.child_script(calls(nested_start_turn(), metrics=usd_usage(0.35)))
    await stack.submit("@0", "agent", _PROMPT | {"max_cost_usd": 1.0})
    inner = await stack.running_child_run(parent)
    await stack.kill()
    assert set(await stack.recover()) == {parent.run_id, inner.run_id}

    proceed = asyncio.Event()
    stack.counting_tool.after_effect = proceed.wait
    continuation = stack.child_script(
        calls(tool_call("append", "gate", line="continued"), metrics=usd_usage(0)),
        answer("must be stopped"),
    )
    await stack.continue_agents()
    await stack.until(lambda: stack.counting_tool.lines == ["continued"])
    # Spend incurred in the still-live nested workflow charges the predecessor while the successor is in a tool.
    stack.run_id = inner.run_id
    stack.child_script(answer("inside", usd_usage(0.70)), agent="helper")
    assert await stack.result("@0", "agent", _PROMPT | {"agent": "helper"}) == "inside"
    await stack.finish_attempt(result="nested report")

    proceed.set()
    stack.run_id = parent.run_id
    await stack.until(lambda: stack.node_job("@0").status in {"completed", "failed"})
    assert len(continuation.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("descendants", [False, True], ids=["own-only", "with-subagent"])
async def test_second_restart_keeps_spend_when_the_first_turn_is_lost(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    descendants: bool,
) -> None:
    """The first restart saves a floor that still exhausts the cap after the first turn's row disappears."""
    run = stack.store.get_run(stack.run_id)
    assert run.max_cost_usd is None
    stack.continues = lambda job: job.kind == "delegation"
    args = _PROMPT | {"max_cost_usd": 1.0}
    stopped = [Await(asyncio.Event().wait), *answer("never")]
    if descendants:
        stack.child_script(answer("helped", usd_usage(0.35)), agent="helper")
        tool = tool_call("run_subagent", "first", task="Help", agent_name="helper")
    else:
        tool = tool_call("read_peer_messages", "first")
    first = stack.child_script(calls(tool, metrics=usd_usage(0.25 if descendants else 0.60)), stopped)
    await stack.submit("@0", "agent", args)
    await stack.until(lambda: len(first.requests) == 2)
    lost_id = delegation_child(stack.node_job("@0")).run_id

    await stack.restart()
    assert await stack.recover() == [run.run_id]
    # Stop after the billed response checkpoints, before the live guard can check the next model request.
    stack.counting_tool.after_effect = asyncio.Event().wait
    stack.child_script(calls(tool_call("append", "second", line="second"), metrics=usd_usage(0.45)))
    await stack.continue_agents()
    await stack.until(lambda: stack.counting_tool.lines == ["second"])
    assert stack.node_job("@0").adapter[SPENT_RUNS_KEY] == [lost_id]
    await stack.restart()

    get_run = ConversationStore.get_run

    def missing_first(store: ConversationStore, run_id: str) -> AnyRunRecord | None:
        return None if run_id == lost_id else get_run(store, run_id)

    monkeypatch.setattr(ConversationStore, "get_run", missing_first)
    forbidden = stack.child_script(answer("must not continue"))
    await stack.continue_agents()
    assert stack.node_job("@0").status == "interrupted"
    assert not forbidden.requests
    assert_budget_facts(stack.store.get_run(run.run_id).budget_stop, 1.05, 1.0)

    assert await stack.recover() == [run.run_id]
    await stack.settled(await stack.submit("@0", "agent", args))
    used = run_usage(stack.store, run.run_id)
    assert (used["cost_usd"], used["cost_unknown"]) == (pytest.approx(1.05), True)


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_cap", [2.0, None], ids=["shared", "private"])
async def test_legacy_continuation_keeps_its_saved_remainder(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    workflow_cap: float | None,
) -> None:
    """An upgrade does not charge spend before a saved remainder against that remainder again."""
    run = stack.store.get_run(stack.run_id)
    stack.store.update_run(run.run_id, run.epoch, max_cost_usd=workflow_cap)
    stack.continues = lambda job: job.kind == "delegation"
    args = _PROMPT | {"max_cost_usd": 1.0}
    interrupted = [Await(asyncio.Event().wait), *answer("never")]
    first = stack.child_script(calls(tool_call("read_peer_messages", "first"), metrics=usd_usage(0.60)), interrupted)
    await stack.submit("@0", "agent", args)
    await stack.until(lambda: len(first.requests) == 2)
    await stack.restart()
    assert await stack.recover() == [run.run_id]

    def legacy_job(child: DelegationChild, **kwargs: Any) -> JobSpec | str:  # noqa: ANN401 - forwards job options
        child.max_cost_usd = 0.40  # The old writer saved the original cap less the first turn's $0.60.
        return delegation_call_job(child, **kwargs)

    with monkeypatch.context() as legacy:
        legacy.setattr(continuation, "delegation_call_job", legacy_job)
        second = stack.child_script(
            calls(tool_call("read_peer_messages", "second"), metrics=usd_usage(0.05)),
            interrupted,
        )
        await stack.continue_agents()
        await stack.until(lambda: len(second.requests) == 2)
    job = stack.node_job("@0")
    assert len(job.adapter[SPENT_RUNS_KEY]) == 1
    del job.adapter[SPENT_WORKFLOW_TURNS_KEY]
    await stack.jobs.save_adapter(job.job_id)

    await stack.restart()
    assert await stack.recover() == [run.run_id]

    async def check_headroom() -> None:
        budget = current_run_cost_budget()
        assert budget is not None
        assert budget.remaining_for_child(running_child_id()) == pytest.approx(0.35)
        assert budget.total_spend_usd == pytest.approx(0.65 if workflow_cap is not None else 0.05)

    stack.child_script([Await(check_headroom), *answer("continued after upgrade", usd_usage(0.30))])
    await stack.continue_agents()
    assert await stack.result("@0", "agent", args) == "continued after upgrade"
    assert run_usage(stack.store, run.run_id)["cost_usd"] == pytest.approx(0.95)
