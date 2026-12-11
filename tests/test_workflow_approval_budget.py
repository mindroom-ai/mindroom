"""Workflow budget admission and accounting across an agent's approval wait and restart."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest

from mindroom.ai_run_metadata import prior_usage_by_run
from mindroom.budgets.run_budget import BudgetLimit, RunCostBudget, binding_budget_facts, lookup_workflow_budget_binding
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.delegation import recovery
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import NodeAdmission, NodeAdmissionRefusal
from mindroom.delegation.sessions import load_retained_subagent_turn, update_subagent_turn
from mindroom.delegation.state import child_execution_identity
from mindroom.delegation.storage import open_child_storage
from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.runs import RunStatus
from mindroom.llm.usage import ProviderCall
from mindroom.workflow_runs.agent_nodes import settle_agent
from mindroom.workflow_runs.limits import node_generation_spend_usd, run_usage
from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.providers.golden_support import pipeline_provider
from tests.support.sessions import delete_runs
from tests.workflow_approval_helpers import (
    WorkflowApprovalCards,
    paused_run,
    workflow_approval_stack,  # noqa: F401 - pytest fixture named gated
    workflow_node,
)
from tests.workflow_helpers import (
    NodeFailed,
    WorkflowStack,
    assert_budget_facts,
    nested_start_turn,
    tool_args,
)

_PROMPT: dict[str, object] = {"prompt": "Write a, then b and c"}


@pytest.mark.parametrize("case", ["workflow", "node", "earlier-write", "unstarted-only", "within-budget"])
@pytest.mark.asyncio
async def test_restarted_approval_prices_own_and_received_spend(  # noqa: PLR0915 - assert both sides of the restart
    gated: WorkflowStack,
    case: str,
) -> None:
    """A stopped approval is admitted on total spend, without executing or charging its calls twice."""
    run = gated.store.get_run(gated.run_id)
    if case != "node":
        gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    args = _PROMPT | ({"max_cost_usd": 1.0} if case == "node" else {})
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    earlier = case == "earlier-write"
    received = case in ("workflow", "node", "within-budget")
    prior = [calls(tool_call("append", "first", line="earlier"))] if earlier else []
    if received:
        gated.child_script(answer("helped", usage(350_000, 0)), agent="helper")
        prior.append(
            calls(tool_call("run_subagent", "help", task="Help", agent_name="helper"), metrics=usage(100_000, 0)),
        )
    spent = 150_000 if case == "within-budget" else 600_000 if received else 1_050_000
    gated.child_script(*prior, calls(tool_call("append", "last", line="new"), metrics=usage(spent, 0)))
    await gated.submit("@0", "agent", args)
    if earlier:
        await gated.until(lambda: cards.asked == ["first"])
        await cards.decide("first")
    await gated.until(lambda: "last" in cards.asked and workflow_node(gated).state is WorkflowNodeState.WAITING)
    job_id = gated.node_job("@0").job_id
    await gated.restart()
    assert await cards.decision("last") is None  # Shutdown itself preserves even an over-budget pause.
    saved_asks = cards.asked.copy()
    continued = gated.child_script(answer("sent", usage(50_000, 0)))
    await gated.continue_agents()
    if case == "within-budget":
        binding = lookup_workflow_budget_binding(gated.run_id)
        assert binding is not None
        assert binding.budget.total_spend_usd == pytest.approx(0.60)
        await gated.until(lambda: len(cards.asked) == len(saved_asks) + 1)
        await cards.decide("last")
        assert await gated.recover() == [gated.run_id]
        assert await gated.result("@0", "agent", args) == "sent"
        assert gated.counting_tool.lines == ["new"]
        assert binding.budget.total_spend_usd == pytest.approx(0.65)
    else:
        assert await cards.decision("last") == "denied"
        assert cards.asked == saved_asks
        job = gated.node_job("@0")
        child = delegation_child(job)
        assert (job.job_id, job.status, child.status) == (job_id, "cancelled", "cancelled")
        facts = child.budget_status
        assert facts is not None
        assert (facts["binding_spend_usd"], facts["binding_cap_usd"]) == pytest.approx((1.05, 1.0))
        stopped = await paused_run(gated)
        assert stopped is not None
        assert stopped.status is RunStatus.cancelled
        assert not stopped.requirements
        assert stopped.child_budget_stop == "stop"
        assert [tool.tool_call_id for tool in stopped.tools or () if tool.never_started] == ["last"]
        run = gated.store.get_run(gated.run_id)
        await settle_agent(gated.engine, run, workflow_node(gated), run.epoch, block=False)
        # A completed delegation may have written too; only no dispatched calls prove cancellation.
        assert workflow_node(gated).state == (
            WorkflowNodeState.INDETERMINATE if earlier or received else WorkflowNodeState.CANCELLED
        )
        assert gated.counting_tool.lines == (["earlier"] if earlier else [])
        assert not continued.requests
        if case == "node":
            # A node cap cannot stop an otherwise uncapped workflow.
            assert await gated.recover() == [gated.run_id]
            gated.child_script(answer("healthy sibling"))
            assert await gated.result("@1", "agent", _PROMPT) == "healthy sibling"
    assert run_usage(gated.store, gated.run_id)["cost_usd"] == pytest.approx(0.65 if case == "within-budget" else 1.05)


@pytest.mark.asyncio
async def test_provider_failure_after_a_billed_empty_reply_is_not_indeterminate(gated: WorkflowStack) -> None:
    """An empty attempt's usage survives without making a later failure a possible write."""

    async def fail() -> None:
        msg = "synthetic model error"
        raise RuntimeError(msg)

    model = gated.child_script(answer("", usage(250_000, 0)), [Await(fail)])
    with pytest.raises(NodeFailed) as failed:
        await gated.result("@0", "agent", _PROMPT)
    assert failed.value.receipt.state == "failed"
    [entry] = gated.tree_usage_entries()
    assert not entry.get("mutation_unknown")
    assert entry["cost_usd"] == pytest.approx(0.25)
    assert len(model.requests) == 2


@pytest.mark.asyncio
async def test_output_limit_after_a_billed_empty_reply_still_corrects_the_schema(gated: WorkflowStack) -> None:
    """A billed, tool-free retry does not make a cut-off answer ineligible for correction."""
    *steps, completed = answer('{"ok":')
    assert isinstance(completed, TurnCompleted)
    model = gated.child_script(
        answer("", usage(250_000, 0)),
        [*steps, replace(completed, stop_reason="output_limit")],
        answer('{"ok": true}'),
    )
    request = _PROMPT | {"schema": {"type": "object", "required": ["ok"]}}
    assert await gated.result("@0", "agent", request) == {"ok": True}
    assert len(model.requests) == 3
    entries = gated.tree_usage_entries()
    assert all(not entry.get("mutation_unknown") for entry in entries)
    assert run_usage(gated.store, gated.run_id)["cost_usd"] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_approval_refusal_after_a_billed_empty_reply_is_cancelled(gated: WorkflowStack) -> None:
    """The empty reply counts toward the budget without weakening the held call's proof it never started."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    model = gated.child_script(
        answer("", usage(600_000, 0)),
        calls(tool_call("append", "held", line="never written"), metrics=usage(450_000, 0)),
    )
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"] and workflow_node(gated).state is WorkflowNodeState.WAITING)
    await gated.kill()
    await gated.continue_agents()

    assert await cards.decision("held") == "denied"
    assert_budget_facts(delegation_child(gated.node_job("@0")).budget_status, 1.05, 1.0)
    run = gated.store.get_run(gated.run_id)
    await settle_agent(gated.engine, run, workflow_node(gated), run.epoch, block=False)
    assert workflow_node(gated).state is WorkflowNodeState.CANCELLED
    [entry] = gated.tree_usage_entries()
    assert not entry.get("mutation_unknown")
    assert entry["cost_usd"] == pytest.approx(1.05)
    assert gated.counting_tool.lines == []
    assert len(model.requests) == 2


@pytest.mark.asyncio
async def test_approval_refusal_preserves_retained_own_spend_on_rebuild(gated: WorkflowStack) -> None:
    """Refusing a paused turn must not replace its retained spend with only the readable portion."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    model = gated.child_script(calls(tool_call("append", "held", line="never written"), metrics=usage(250_000, 0)))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"] and workflow_node(gated).state is WorkflowNodeState.WAITING)
    await gated.kill()
    paths = gated.context.runtime_paths
    turn = await load_retained_subagent_turn(delegation_child(gated.node_job("@0")), paths)
    assert turn is not None
    assert turn.own_cost_usd == pytest.approx(0.25)
    # A newer retained price includes earlier charges that the run no longer exposes.
    await update_subagent_turn(replace(turn, cost_usd=1.05), paths)

    await gated.continue_agents()
    assert await cards.decision("held") == "denied"
    job = gated.node_job("@0")
    assert job.status == "cancelled"
    stopped = delegation_child(job)
    assert_budget_facts(stopped.budget_status, 1.05, 1.0)
    assert stopped.own_cost_usd == pytest.approx(1.05)
    assert stopped.own_cost_unknown
    run = gated.store.get_run(gated.run_id)
    node = workflow_node(gated)
    await settle_agent(gated.engine, run, node, run.epoch, block=False)
    assert workflow_node(gated).state is WorkflowNodeState.CANCELLED
    assert gated.counting_tool.lines == []
    assert len(model.requests) == 1
    assert run_usage(gated.store, run.run_id)["cost_usd"] == pytest.approx(1.05)
    gated.engine.unbind_run_budget(run.run_id)

    fresh = replace(node, key="@1", idx=1, handle=None)
    refused = await gated.engine.admit_node_turn(run.run_id, fresh.key, fresh.generation, new_node=fresh)
    assert isinstance(refused, NodeAdmissionRefusal)
    assert refused.limit is not None
    assert refused.limit.remaining_usd == 0
    assert (rebuilt := lookup_workflow_budget_binding(run.run_id)) is not None
    assert rebuilt.budget.total_spend_usd == pytest.approx(1.05)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workflow_cap", "mode"),
    [(2.0, "restart"), (2.0, "attach"), (None, "restart"), (None, "live")],
    ids=["shared-restart", "live-attachment", "private-restart", "private-live"],
)
async def test_approval_counts_nested_workflow_against_its_invoking_node(
    gated: WorkflowStack,
    workflow_cap: float | None,
    mode: str,
) -> None:
    """Nested inline delivery has no receipt; the nested ledger still consumes the invoking node's cap."""
    parent = gated.store.get_run(gated.run_id)
    gated.store.update_run(parent.run_id, parent.epoch, max_cost_usd=workflow_cap)
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    nested = nested_start_turn()
    gated.child_script(
        calls(nested, metrics=usage(50_000, 0)),
        answer("inside", usage(350_000, 0)),
        calls(tool_call("append", "held", line="never written"), metrics=usage(650_000, 0)),
        answer("must not resume"),
    )
    held = await gated.submit("@0", "agent", _PROMPT | {"max_cost_usd": 1.0})
    child = await gated.running_child_run(parent)
    gated.run_id = child.run_id
    assert await gated.result("@0", "agent", _PROMPT) == "inside"
    await gated.finish_attempt(result="nested report")

    gated.run_id = parent.run_id
    await gated.until(lambda: cards.asked == ["held"])
    if mode != "live":
        await gated.kill()
        if mode == "attach":
            caller = RunCostBudget(5)
            await gated.engine.ensure_run_budget(parent, budget=caller)
            assert caller.total_spend_usd == 0
        await gated.continue_agents()
        assert await cards.decision("held") == "denied"
    else:
        await cards.decide("held")
        await gated.settled(held)
    assert cards.asked == ["held"]
    assert gated.counting_tool.lines == []
    assert gated.node_job("@0").status == "cancelled"
    facts = delegation_child(gated.node_job("@0")).budget_status
    assert_budget_facts(facts, 1.05, 1.0)
    if workflow_cap is not None:
        assert (binding := lookup_workflow_budget_binding(parent.run_id)) is not None
        assert binding.budget.total_spend_usd == pytest.approx(0 if mode == "attach" else 1.05)


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_cap", [2.0, None], ids=["shared", "private"])
async def test_restarted_approval_charges_only_the_nested_resume_to_its_invoking_node(
    gated: WorkflowStack,
    workflow_cap: float | None,
) -> None:
    """The node that resumed a nested run owns its new spend, not its original node's spend."""
    parent = gated.store.get_run(gated.run_id)
    gated.store.update_run(parent.run_id, parent.epoch, max_cost_usd=workflow_cap)
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    nested = nested_start_turn("start")
    gated.child_script(
        calls(nested, metrics=usage(50_000, 0)),
        answer("original nested turn", usage(250_000, 0)),
        answer("original caller", usage(30_000, 0)),
    )
    started = await gated.submit("@0", "agent", _PROMPT)
    child = await gated.running_child_run(parent)
    gated.run_id = child.run_id
    assert await gated.result("@0", "agent", _PROMPT) == "original nested turn"
    await gated.finish_attempt(result="original nested report")
    gated.run_id = parent.run_id
    assert (await gated.settled(started)).result == "original caller"

    resume = tool_call("workflow_write", "resume", action="resume", run_id=child.run_id, rerun=["n1"])
    gated.child_script(
        calls(resume, metrics=usage(50_000, 0)),
        answer("resumed nested turn", usage(350_000, 0)),
        calls(tool_call("append", "held", line="never written"), metrics=usage(650_000, 0)),
    )
    await gated.submit("@1", "agent", _PROMPT | {"max_cost_usd": 1.0})
    await gated.until(lambda: gated.store.get_run(child.run_id).attempt == 2)
    gated.run_id = child.run_id
    assert await gated.result("@0", "agent", _PROMPT) == "resumed nested turn"
    await gated.finish_attempt(result="resumed nested report")
    gated.run_id = parent.run_id
    await gated.until(lambda: cards.asked == ["held"])

    await gated.kill()
    await gated.continue_agents()
    assert gated.node_job("@1").status == "cancelled"
    assert cards.saved()["held"][1] == "denied"
    assert cards.asked == ["held"]
    assert gated.counting_tool.lines == []
    facts = delegation_child(gated.node_job("@1")).budget_status
    assert_budget_facts(facts, 1.05, 1.0)
    if workflow_cap is not None:
        assert (binding := lookup_workflow_budget_binding(parent.run_id)) is not None
        assert binding.budget.total_spend_usd == pytest.approx(1.38)
    run = gated.store.get_run(parent.run_id)
    node = gated.store.get_node(run.run_id, "@1")
    assert node is not None
    await settle_agent(gated.engine, run, node, run.epoch, block=False)
    assert run_usage(gated.store, parent.run_id)["cost_usd"] == pytest.approx(1.38)
    assert node_generation_spend_usd(gated.store, node) == pytest.approx(1.05)


@pytest.mark.asyncio
@pytest.mark.parametrize("independent", [False, True], ids=["script", "independent"])
async def test_restarted_approval_does_not_bill_another_resume_to_the_original_agent(
    gated: WorkflowStack,
    independent: bool,
) -> None:
    """Neither kind of resume charges the original agent, including when it needs a schema correction."""
    parent = gated.store.get_run(gated.run_id)
    gated.store.update_run(parent.run_id, parent.epoch, max_cost_usd=2.0)
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    nested = nested_start_turn("start")
    gated.child_script(
        calls(nested, metrics=usage(50_000, 0)),
        answer("original nested turn", usage(350_000, 0)),
        calls(tool_call("append", "held", line="approved"), metrics=usage(450_000, 0)),
    )
    args = _PROMPT | {"max_cost_usd": 1.0, "schema": {"type": "object"}}
    await gated.submit("@0", "agent", args)
    child = await gated.running_child_run(parent)
    gated.run_id = child.run_id
    assert await gated.result("@0", "agent", _PROMPT) == "original nested turn"
    await gated.finish_attempt(result="original nested report")
    gated.run_id = parent.run_id
    await gated.until(lambda: cards.asked == ["held"])
    delegate = delegation_child(gated.node_job("@0")).delegation_id

    gated.child_script(answer("script's nested turn", usage(350_000, 0)))
    request = {"action": "resume", "run_id": child.run_id, "rerun": ["n1"]}
    if independent:
        await gated.call("workflow_write", **request)
        resumed = None
    else:
        resumed = await gated.submit("@1", "tool", tool_args("workflow", "workflow_write", **request))
    await gated.until(lambda: gated.store.get_run(child.run_id).attempt == 2)
    gated.run_id = child.run_id
    assert await gated.result("@0", "agent", _PROMPT) == "script's nested turn"
    await gated.finish_attempt(result="script's nested report")
    gated.run_id = parent.run_id
    if resumed is not None:
        assert (await gated.settled(resumed)).state == "completed"
    expected = 0.85 if independent else 1.20
    assert (live := lookup_workflow_budget_binding(parent.run_id)) is not None
    assert live.budget.remaining_for_child(delegate) == pytest.approx(0.15)

    await gated.kill()
    await gated.continue_agents()
    assert (rebuilt := lookup_workflow_budget_binding(parent.run_id)) is not None
    assert gated.node_job("@0").status == "awaiting_approval"
    assert live.budget.total_spend_usd == pytest.approx(expected)
    assert rebuilt.budget.total_spend_usd == pytest.approx(expected)
    assert rebuilt.budget.remaining_for_child(delegate) == pytest.approx(0.15)
    assert await gated.recover() == [parent.run_id]
    gated.child_script(answer("not JSON", usage(20_000, 0)), answer('{"sent": true}', usage(30_000, 0)))
    await cards.decide("held")
    assert await gated.result("@0", "agent", args) == {"sent": True}
    assert gated.counting_tool.lines == ["approved"]
    assert run_usage(gated.store, parent.run_id)["cost_usd"] == pytest.approx(expected + 0.05)


def _enable_model_switch(stack: WorkflowStack) -> None:
    config = stack.context.config
    config.agents["watcher"].tools = [*config.agents["watcher"].tools, "thread_model"]
    config.agents["watcher"].allowed_subagent_models = ["default", "alternate"]
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate", pricing=ModelPricing(input=1, output=2))


@pytest.mark.asyncio
async def test_approval_refusal_with_a_missing_model_switch_predecessor(gated: WorkflowStack) -> None:
    """The held call never ran, but its missing predecessor may have written before switching models."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    config, paths = gated.context.config, gated.context.runtime_paths
    _enable_model_switch(gated)
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    model = gated.child_script(
        calls(tool_call("append", "first", line="earlier")),
        calls(tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")),
        calls(tool_call("append", "held", line="never written"), metrics=usage(1_050_000, 0)),
    )
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["first"])
    await cards.decide("first")
    await gated.until(
        lambda: cards.asked == ["first", "held"] and workflow_node(gated).state is WorkflowNodeState.WAITING,
    )
    await gated.kill()
    child = delegation_child(gated.node_job("@0"))
    paused = await recovery.paused_for_approval(child, config, paths)
    assert paused is not None
    [prior_id] = prior_usage_by_run(paused.metadata)
    storage = open_child_storage(config, paths, child_execution_identity(child))
    assert prior_id in delete_runs(storage, [prior_id], session_id=child.session_id)
    assert storage.get_run(prior_id) is None

    await gated.continue_agents()
    assert await cards.decision("held") == "denied"
    assert gated.node_job("@0").status == "cancelled"
    stopped = await paused_run(gated)
    assert stopped is not None
    assert stopped.status is RunStatus.cancelled
    assert [tool.tool_call_id for tool in stopped.tools or () if tool.never_started] == ["held"]
    run = gated.store.get_run(gated.run_id)
    await settle_agent(gated.engine, run, workflow_node(gated), run.epoch, block=False)
    assert workflow_node(gated).state is WorkflowNodeState.INDETERMINATE
    [entry] = gated.tree_usage_entries()
    assert entry["mutation_unknown"] is True
    assert (entry["cost_usd"], entry["input_tokens"]) == pytest.approx((1.05, 1_050_000))
    assert entry["mutating_tool_calls"] == 0
    assert gated.counting_tool.lines == ["earlier"]
    assert len(model.requests) == 3


@pytest.mark.asyncio
async def test_sibling_admission_prices_the_latest_attempt_after_a_model_switch(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A paused turn's saved job can name the pre-switch run even though its latest run owns the approval."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    config = gated.context.config
    _enable_model_switch(gated)
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    sibling = gated.child_script(
        calls(tool_call("text", "checkpoint", size=1), metrics=usage(500_000, 0)),
        [Await(asyncio.Event().wait)],
        agent="helper",
    )
    await gated.submit("@1", "agent", _PROMPT | {"agent": "helper"})
    await gated.until(lambda: len(sibling.requests) == 2)
    gated.child_script(
        calls(tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")),
        calls(tool_call("append", "held", line="never written"), metrics=usage(600_000, 0)),
    )
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    await gated.kill()
    switched_job = gated.node_job("@0")
    held = gated.jobs.awaiting_continuation
    assert {job.job_id for job in held()} == {gated.node_job("@1").job_id, switched_job.job_id}
    # The defect only matters if the other sibling is considered before the paused turn.
    monkeypatch.setattr(
        gated.jobs,
        "awaiting_continuation",
        lambda: tuple(sorted(held(), key=lambda job: job.job_id == switched_job.job_id)),
    )
    child = delegation_child(switched_job)
    paused = await recovery.paused_for_approval(child, config, gated.context.runtime_paths)
    assert paused is not None
    assert paused.run_id != child.run_id

    forbidden = gated.child_script(answer("must not resume"), agent="helper")
    await gated.continue_agents()
    assert not forbidden.requests
    assert gated.node_job("@1").status == "interrupted"
    assert (binding := lookup_workflow_budget_binding(run.run_id)) is not None
    assert binding.budget.total_spend_usd == pytest.approx(1.10)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("restart", "cross_after_approval"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["live-at-limit", "restart-at-limit", "live-crosses-limit", "restart-crosses-limit"],
)
async def test_approval_prices_billed_predecessor_after_a_model_switch(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    restart: bool,
    cross_after_approval: bool,
) -> None:
    """The previous model's billed attempts can cost more than the metrics carried to the paused run."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    config, paths = gated.context.config, gated.context.runtime_paths
    _enable_model_switch(gated)
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    paused_tokens = 200_000 if cross_after_approval else 400_000
    model = gated.child_script(
        calls(
            tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall"),
            metrics=usage(50_000, 0),
        ),
        calls(tool_call("append", "held", line="approved"), metrics=usage(paused_tokens, 0)),
        calls(tool_call("text", "after", size=1), metrics=usage(300_000, 0)),
        answer("must not send another request"),
    )
    gated.script_agents(monkeypatch, provider=pipeline_provider)
    held = await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    child = delegation_child(gated.node_job("@0"))
    paused = await recovery.paused_for_approval(child, config, paths)
    assert paused is not None
    [prior_id] = prior_usage_by_run(paused.metadata)
    storage = open_child_storage(config, paths, child_execution_identity(child))
    # Simulate a billed failed attempt retained in the usage ledger, but absent from the carried metrics.
    call = ProviderCall(
        provider_attempt_id="billed-retry",
        provider="openai",
        started_at=0,
        duration_ms=20,
        outcome="failed",
        cost_usd=0.60,
        tokens=usage(600_000, 0).tokens,
    )
    with storage.transaction(write=True) as connection:
        connection.execute(
            f"UPDATE {storage.names.usage} SET usage_data = json_insert(usage_data, '$.provider_calls[#]', json(?)) "  # noqa: S608 - storage table name
            "WHERE session_id = ? AND run_id = ?",
            (json.dumps(call.to_dict()), child.session_id, prior_id),
        )

    assert call in await asyncio.to_thread(
        storage.run_provider_calls,
        child.session_id,
        [prior_id],
        include_members=False,
    )

    if restart:
        await gated.kill()
        await gated.continue_agents()
        await gated.until(lambda: len(cards.asked) > 1 or gated.node_job("@0").status == "cancelled")
        if not cross_after_approval:
            assert cards.asked == ["held"]
            assert await cards.decision("held") == "denied"
    if cross_after_approval or not restart:
        await cards.decide("held")
        if restart:
            await gated.until(lambda: gated.node_job("@0").status in TERMINAL_STATUSES)
        else:
            await gated.settled(held)
    assert gated.counting_tool.lines == (["approved"] if cross_after_approval else [])
    assert len(model.requests) == (3 if cross_after_approval else 2)
    facts = delegation_child(gated.node_job("@0")).budget_status
    assert_budget_facts(facts, 1.15 if cross_after_approval else 1.05, 1.0)


@pytest.mark.asyncio
async def test_sibling_can_exhaust_workflow_while_card_is_open(gated: WorkflowStack) -> None:
    """A real approval is not proof of dispatch; recheck once it is answered, before its tool starts."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    model = gated.child_script(
        calls(tool_call("append", "held", line="never written"), metrics=usage(400_000, 0)),
        answer("sibling used the remainder", usage(650_000, 0)),
        answer("the approved call must not run"),
    )
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    assert await gated.result("@1", "agent", _PROMPT) == "sibling used the remainder"
    await cards.decide("held")
    with pytest.raises(NodeFailed) as failed:
        await gated.result("@0", "agent", _PROMPT)
    assert failed.value.receipt.state == "cancelled"
    assert gated.counting_tool.lines == []
    assert len(model.requests) == 2
    frame = await paused_run(gated)
    assert frame is not None
    assert frame.status is RunStatus.cancelled
    assert not frame.requirements
    assert frame.tools is not None
    assert frame.tools[0].never_started
    facts = delegation_child(gated.node_job("@0")).budget_status
    assert_budget_facts(facts, 1.05, 1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("shared", [True, False], ids=["shared-child-pool", "node-only"])
async def test_post_approval_stop_supersedes_prior_node_stop_only_for_shared_scope(
    gated: WorkflowStack,
    shared: bool,
) -> None:
    """The caller's pool can be exhausted below the run cap; the saved stop must report the right bound."""
    run = gated.store.get_run(gated.run_id)
    budget = RunCostBudget(2.0, child_budget_fraction=0.5)
    gated.engine.bind_run_budget(run, budget)
    earlier = BudgetLimit("explicit_cap", 0.12, 0.10)
    await gated.engine.note_node_budget_stop(run, earlier)
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    model = gated.child_script(
        calls(tool_call("append", "held", line="never written"), metrics=usage(400_000, 0)),
        answer("sibling used the rest of the pool", usage(650_000, 0)),
    )
    args = _PROMPT if shared else {**_PROMPT, "max_cost_usd": 0.35}
    held = await gated.submit("@0", "agent", args)
    await gated.until(lambda: cards.asked == ["held"])
    if shared:
        assert await gated.result("@1", "agent", _PROMPT) == "sibling used the rest of the pool"
    await cards.decide("held")
    assert (await gated.settled(held)).state == "cancelled"
    assert gated.counting_tool.lines == []
    assert len(model.requests) == (2 if shared else 1)

    child_stop = delegation_child(gated.node_job("@0")).budget_status
    assert child_stop is not None
    assert child_stop["limiting_scope"] == ("child_pool" if shared else "explicit_cap")
    assert (child_stop["binding_spend_usd"], child_stop["binding_cap_usd"]) == pytest.approx(
        (1.05, 1.0) if shared else (0.40, 0.35),
    )
    saved = gated.store.get_run(run.run_id).budget_stop
    assert saved is not None
    assert saved == (binding_budget_facts(child_stop) if shared else earlier.facts())


@pytest.mark.asyncio
@pytest.mark.parametrize("posted", [False, True], ids=["only-checkpoint", "already-posted"])
async def test_live_ledger_attachment_does_not_rebill_a_saved_checkpoint(gated: WorkflowStack, posted: bool) -> None:
    """The attached caller is not billed for a saved turn, even if its usage was already posted."""
    parent = gated.store.get_run(gated.run_id)
    child = await gated.start(
        "def main(args): return 'nested'",
        parent_run_id=parent.run_id,
        owner="nested:checkpoint",
        max_cost_usd=1.0,
    )
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="not sent"), metrics=usage(600_000, 0)))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    await gated.kill()

    # Crash after the paused job's own turn posted but before its node settled.
    if posted:
        assert gated.store.add_usage(child.run_id, "@0", 1, 1, child.attempt, {"cost_usd": 0.60})
    caller = RunCostBudget(1.0)
    gated.engine.bind_run_budget(parent, caller)
    job = gated.node_job("@0")
    turn = delegation_child(job)
    record = await recovery.paused_for_approval(turn, gated.context.config, gated.context.runtime_paths)
    assert record is not None
    admitted = await gated.engine.admit_node_turn(child.run_id, "@0", 1, job_id=job.job_id, retained=(turn, record))
    assert isinstance(admitted, NodeAdmission)
    assert (binding := lookup_workflow_budget_binding(child.run_id)) is not None
    assert binding.budget is caller
    assert caller.remaining_for_child(binding.scope_key) == pytest.approx(0.40)
    assert caller.total_spend_usd == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("outer_first", [True, False], ids=["owner-first", "child-first"])
async def test_restart_admission_shares_budget_with_script_resumed_top_level_run(
    gated: WorkflowStack,
    outer_first: bool,
) -> None:
    """The live owner, not the original launch ancestry, determines the ledger in either recovery order."""
    parent = gated.store.get_run(gated.run_id)
    gated.store.update_run(parent.run_id, parent.epoch, max_cost_usd=1.0)
    child = await gated.start('def main(args): return "initial"', max_cost_usd=1.0)
    await gated.finish_attempt(result="initial")
    gated.run_id = parent.run_id
    await gated.submit("@0", "tool", tool_args("workflow", "workflow_write", action="resume", run_id=child.run_id))
    await gated.until(lambda: gated.store.get_run(child.run_id).attempt == 2)
    child = gated.store.get_run(child.run_id)
    assert child.parent_run_id is None
    assert (child.owner or "").startswith(f"nested-caller:{parent.run_id}:")
    for run in (parent, child):
        assert gated.store.add_usage(run.run_id, "@settled", 1, 1, run.attempt, {"cost_usd": 0.60})

    await gated.kill()
    order = (parent, child) if outer_first else (child, parent)
    admissions = []
    for run in order:
        fresh = WorkflowNode(
            run_id=run.run_id,
            key="@new",
            kind="agent",
            lane="",
            idx=0,
            digest="new",
            attempt=run.attempt,
            request=_PROMPT,
            state=WorkflowNodeState.RUNNING,
        )
        admissions.append(await gated.engine.admit_node_turn(run.run_id, fresh.key, 1, new_node=fresh))
    assert all(isinstance(admitted, NodeAdmissionRefusal) for admitted in admissions), admissions
    outer = lookup_workflow_budget_binding(parent.run_id)
    assert outer is not None
    assert run_usage(gated.store, parent.run_id)["cost_usd"] == pytest.approx(1.20)
    for run in order:
        binding = lookup_workflow_budget_binding(run.run_id)
        assert binding is not None
        assert binding.budget.total_spend_usd == pytest.approx(1.20)
        assert binding.budget is outer.budget
