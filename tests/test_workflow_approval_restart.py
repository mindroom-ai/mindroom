"""Tests for an agent of a workflow run that waits for an approval when MindRoom stops.

Level: engine harness (`WorkflowStack`) with the real job runtime, real delegation and the real approval journal; each
agent's model is scripted. A stop is orderly (`restart()`) or a kill (`kill()`), which keeps only what was saved.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from mindroom.ai_run_metadata import prior_usage_by_run
from mindroom.approval import manager as approval_manager
from mindroom.budgets.run_budget import BudgetLimit, RunCostBudget, binding_budget_facts, lookup_workflow_budget_binding
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import WORKFLOW_PEER_ACK_SEQS
from mindroom.delegation import continuation, recovery
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import NodeAdmission, NodeAdmissionRefusal
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.state import (
    APPROVAL_TOOLKITS_KEY,
    RESTART_INTERRUPTION_REASON,
    child_card_id,
    child_execution_identity,
    child_scope,
)
from mindroom.delegation.storage import open_child_storage
from mindroom.event_journal.approval_calls import CallKey, tool_job_run_id
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.event_journal.opening import _event_journal_sqlite_path
from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.history.storage import new_scope_session
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.llm.usage import ProviderCall
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs.agent_nodes import _never_started, settle_agent
from mindroom.workflow_runs.limits import node_generation_spend_usd, run_usage
from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.providers.golden_support import pipeline_provider
from tests.tool_job_helpers import (
    _JOB_CARD_PRINCIPAL,
    FakeApprovalTransport,
    job_card_decision,
    reserve_job_card,
    wait_for_status,
)
from tests.workflow_helpers import (
    NodeFailed,
    WorkflowStack,
    assert_budget_facts,
    nested_start_turn,
    tool_args,
    workflow_stack,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
    from mindroom.delegation.state import DelegationChild
    from mindroom.event_journal.approval_calls import BackgroundApprovalDecision

_PROMPT: dict[str, object] = {"prompt": "Write a, then b and c"}


@dataclass
class _Cards:
    """Stand in for the approval manager over the stack's real journal: a card is one saved call, and so is its decision.

    What a person decided is read from the journal, so it survives a restart as it does in production; `asked` holds
    every request for a card, also one for a call whose card is open already, which reserves nothing more.
    """

    stack: WorkflowStack
    asked: list[str] = field(default_factory=list)
    posted: list[str] = field(default_factory=list)
    """The cards in the room, by the child's call: a call that has its card gets no second one."""
    transport: FakeApprovalTransport = field(default_factory=FakeApprovalTransport)

    async def request_background_approval(
        self,
        *,
        origin: BackgroundScriptToolOrigin,
        tool_name: str,
        **_options: object,
    ) -> BackgroundApprovalDecision:
        await reserve_job_card(self.stack.jobs.journal, origin.run_id, origin.call_id, tool_name=tool_name)
        call_id = origin.call_id.rpartition(":")[2]
        self.asked.append(call_id)
        if call_id not in self.posted:
            self.posted.append(call_id)
        while (decision := await job_card_decision(self.stack.jobs.journal, origin.run_id, origin.call_id)) is None:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        return decision

    def _call(self, call_id: str) -> tuple[str, str]:
        job = self.stack.node_job("@0")
        return tool_job_run_id(job.job_id), child_card_id(delegation_child(job).delegation_id, call_id)

    async def decide(self, call_id: str, status: str = "approved") -> None:
        """Answer the open card of the child's call *call_id*, as the requester's click does."""
        approvals = self.stack.jobs.journal.principal(_JOB_CARD_PRINCIPAL).approvals
        recorded = await approvals.resolve_approval_call(
            CallKey.detached(*self._call(call_id)),
            requested_status=status,  # type: ignore[arg-type]
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by=self.stack.context.requester_id),
        )
        assert recorded.recorded

    async def settle_pending_background_approvals(self, run_id: str, *, reason: str) -> int:
        """Deny the cards of one job that are still open, as the approval manager does."""
        approvals = self.stack.jobs.journal.principal(_JOB_CARD_PRINCIPAL).approvals
        return len(await approvals.deny_pending_detached_calls(owner_id=run_id, reason=reason))

    def saved(self) -> dict[str, tuple[int, str | None]]:
        """Return every card the journal holds, by the child's call: when it expires and how it was decided."""
        path = _event_journal_sqlite_path(self.stack.context.runtime_paths.storage_root)
        with closing(sqlite3.connect(path)) as journal:
            rows = journal.execute("SELECT tool_call_id, expires_at_ns, decision FROM approval_calls").fetchall()
        return {str(call_id).rpartition(":")[2]: (expires, decision) for call_id, expires, decision in rows}

    async def decision(self, call_id: str) -> str | None:
        """Return what the journal holds for the card of the child's call *call_id*; None while it is open."""
        decided = await job_card_decision(self.stack.jobs.journal, *self._call(call_id))
        return None if decided is None else decided.status


@pytest_asyncio.fixture
async def gated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """The harness with the real job runtime and scripted agents; `append` asks for an approval, on `stack.cards`."""
    with workflow_stack(
        tmp_path,
        extra_tools=("workflow",),
        other_agents=("helper",),
        delegate_to=("helper",),
        pricing=ModelPricing(input=1, output=2),
    ) as stack:
        monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
        stack.continues = lambda job: job.kind == "delegation"
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        stack.cards = _Cards(stack)  # type: ignore[attr-defined]
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: stack.cards)  # type: ignore[attr-defined]
        yield stack
        await stack.close()


def _node(stack: WorkflowStack, key: str = "@0") -> WorkflowNode:
    node = stack.store.get_node(stack.run_id, key)
    assert node is not None
    return node


async def _paused_run(stack: WorkflowStack) -> RunRecord | None:
    """Return the run the agent's job names, as the child's own storage holds it."""
    child = delegation_child(stack.node_job("@0"))
    return await read_child_run(child, stack.context.config, stack.context.runtime_paths)


async def _waiting_on_two_cards(stack: WorkflowStack, *, decided: bool) -> _Cards:
    """Let the agent write `a` after its approval, then ask for `b` and `c` at once; with *decided*, approve `b`."""
    cards: _Cards = stack.cards  # type: ignore[attr-defined]
    stack.child_script(
        calls(tool_call("append", "c1", line="a")),
        calls(tool_call("append", "c2", line="b"), tool_call("append", "c3", line="c")),
        answer("sent"),
    )
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: cards.asked == ["c1"])
    await cards.decide("c1")
    await stack.until(lambda: sorted(cards.asked) == ["c1", "c2", "c3"])
    await stack.until(lambda: _node(stack).state is WorkflowNodeState.WAITING)
    if decided:
        await cards.decide("c2")
    return cards


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["graceful", "kill"])
async def test_paused_child_run_survives_a_graceful_restart_and_a_kill(gated: WorkflowStack, stop: str) -> None:
    """Step 0: after either stop the child's run is still paused on its calls, and the cards keep what was decided."""
    cards = await _waiting_on_two_cards(gated, decided=True)

    await (gated.restart() if stop == "graceful" else gated.kill())

    run = await _paused_run(gated)
    assert run is not None
    assert run.status is RunStatus.paused
    assert [tool.tool_call_id for tool in run.tools or () if tool.is_paused] == ["c2", "c3"]
    assert (await cards.decision("c2"), await cards.decision("c3")) == ("approved", None)
    assert gated.counting_tool.lines == ["a"]


async def _stopped(stack: WorkflowStack, stop: str) -> None:
    """Stop the primary in the way *stop* names and run the next one's passes: the agents' jobs, then the runs."""
    await (stack.restart() if stop == "graceful" else stack.kill())
    await stack.continue_agents()
    # The job that goes on with its paused turn never reads as working: a stop right now finds it waiting again.
    assert stack.node_job("@0").status == "awaiting_approval"
    assert await stack.recover() == [stack.run_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["graceful", "kill"])
@pytest.mark.parametrize("moment", ["before", "after"])
async def test_crash_on_either_side_of_an_approval_decision_does_not_repeat_a_write(
    gated: WorkflowStack,
    stop: str,
    moment: str,
) -> None:
    """The agent wrote `a` and waits on two cards; the stop comes before or after the first was approved.

    The next primary resumes the same paused turn: no call gets a second card, a decision that was given stands, the
    open card keeps its expiry, and each line is written once.
    """
    cards = await _waiting_on_two_cards(gated, decided=moment == "after")
    before, job_id, requests = cards.saved(), gated.node_job("@0").job_id, len(gated.models["watcher"].requests)

    await _stopped(gated, stop)
    # The stopped turn's own model goes on: the agent is not sent its task again.
    gated.child_script(answer("sent"))
    waiting = asyncio.ensure_future(gated.result("@0", "agent", _PROMPT))
    await gated.until(lambda: _node(gated).state is WorkflowNodeState.WAITING)

    assert (cards.posted, cards.saved(), gated.counting_tool.lines) == (["c1", "c2", "c3"], before, ["a"])
    if moment == "before":
        await cards.decide("c2")
    await cards.decide("c3")

    assert await waiting == "sent"
    node, job = _node(gated), gated.node_job("@0")
    assert (node.generation, job.job_id, job.status) == (1, job_id, "completed")
    # The job no longer says it waits for approvals, so a later wait of another kind is not taken for one.
    assert job.adapter.get("wait") is None
    assert (cards.posted, sorted(gated.counting_tool.lines)) == (["c1", "c2", "c3"], ["a", "b", "c"])
    # One more request: the answer after the approved calls. The task was not sent a second time.
    assert (len(gated.models["watcher"].requests), requests) == (1, 2)


@pytest.mark.asyncio
async def test_relaunch_with_a_relaxed_policy_resumes_the_childs_work_timeout(gated: WorkflowStack) -> None:
    """A recovered approval wait ends even when the new policy permits the tool without a new card."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    meta = {"timeout": 10.0}
    gated.child_script(calls(tool_call("append", "c1", line="a")))
    await gated.submit("@0", "agent", _PROMPT, meta)
    await gated.until(lambda: cards.asked == ["c1"] and _node(gated).waiting_on == "approval")
    before = gated.node_job("@0")
    assert (before.status, before.adapter.get("wait")) == ("awaiting_approval", "approval")
    finish = asyncio.Event()
    gated.counting_tool.after_effect = finish.wait
    gated.owner_options["require_approval"] = ()

    await _stopped(gated, "graceful")
    gated.child_script(answer("sent"))
    receipt = await gated.submit("@0", "agent", _PROMPT, meta)
    await gated.until(lambda: gated.counting_tool.lines == ["a"])
    job = gated.node_job("@0")
    assert (job.job_id, job.status, job.adapter.get("wait"), cards.asked) == (before.job_id, "running", None, ["c1"])
    await gated.until(lambda: _node(gated).state is WorkflowNodeState.RUNNING)
    node = _node(gated)
    assert node.waiting_on is None
    assert node.handle is not None
    assert node.handle.work_until is not None
    assert node.handle.work_left is None
    finish.set()
    assert (await gated.settled(receipt)).result == "sent"


@pytest.mark.asyncio
async def test_agent_that_waits_through_two_stops_is_resumed_once_and_its_usage_is_counted_once(
    gated: WorkflowStack,
) -> None:
    """A wait outlasts any number of restarts, which are none that cut the agent short: the same turn, the same cards."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "c1", line="a"), metrics=usage(7, 2)), answer("sent", usage(5, 3)))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: _node(gated).state is WorkflowNodeState.WAITING)

    await _stopped(gated, "graceful")
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: _node(gated).state is WorkflowNodeState.WAITING)
    await _stopped(gated, "kill")
    await _stopped(gated, "graceful")
    gated.child_script(answer("sent", usage(5, 3)))
    waiting = asyncio.ensure_future(gated.result("@0", "agent", _PROMPT))
    await gated.until(lambda: _node(gated).state is WorkflowNodeState.WAITING)
    assert (cards.posted, gated.counting_tool.lines) == (["c1"], [])
    await cards.decide("c1")

    assert await waiting == "sent"
    totals = gated.store.usage_summary(gated.run_id).totals
    assert (totals["input_tokens"], totals["output_tokens"], totals["tool_calls"]) == (12, 5, 1)
    assert (gated.counting_tool.lines, _node(gated).generation) == (["a"], 1)


@pytest.mark.asyncio
async def test_stop_of_the_run_ends_an_agent_that_still_waits_to_be_resumed(gated: WorkflowStack) -> None:
    """A run that is cancelled before its waiting agent was resumed ends that agent: its open card is closed."""
    cards = await _waiting_on_two_cards(gated, decided=False)
    await gated.kill()
    job_id = gated.node_job("@0").job_id
    assert [job.job_id for job in gated.jobs.awaiting_continuation()] == [job_id]

    await gated.engine.cancel(gated.run_id, reason="Stopped.")
    await wait_for_status(gated.jobs, job_id, "cancelled")

    saved, run = cards.saved(), await _paused_run(gated)
    assert (saved["c2"][1], saved["c3"][1], gated.counting_tool.lines) == ("denied", "denied", ["a"])
    # Only a stop of MindRoom leaves a turn paused: a cancelled agent's turn is over. It had appended its first
    # line, so no resume runs it again without `rerun`.
    ended = (_node(gated).state, run is not None and run.status)
    assert ended == (WorkflowNodeState.INDETERMINATE, RunStatus.cancelled)


@pytest.mark.asyncio
async def test_agent_that_waits_for_a_person_in_another_way_ends_at_the_restart_as_before(gated: WorkflowStack) -> None:
    """Only a wait for approvals is one to go on from: a job that waits and does not say for what ends, as it did."""
    await _waiting_on_two_cards(gated, decided=False)
    job = gated.node_job("@0")
    # Arranged: what a call that waits for a person outside the approval cards leaves, as a secret request does.
    await gated.jobs.save_adapter(job.job_id, wait=None)

    await gated.kill()

    assert (gated.node_job("@0").status, gated.jobs.awaiting_continuation()) == ("interrupted", ())
    assert await gated.recover() == [gated.run_id]
    with pytest.raises(NodeFailed) as stopped:
        await gated.result("@0", "agent", _PROMPT)
    assert (stopped.value.kind, gated.counting_tool.lines) == ("indeterminate", ["a"])


@pytest.mark.asyncio
async def test_child_with_a_started_unrecorded_call_is_indeterminate(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn that cannot be resumed and holds a call that started and never ended is not continued, nor run again."""
    cards = await _waiting_on_two_cards(gated, decided=False)

    async def unloadable(*_args: object, **_options: object) -> None:
        return None

    monkeypatch.setattr(recovery, "paused_for_approval", unloadable)
    await gated.kill()
    read = read_child_run

    async def with_open_call(*args: object, **options: object) -> object:
        run = await read(*args, **options)  # type: ignore[arg-type]
        assert run is not None
        return replace(run, tools=[*(run.tools or ()), ToolExecution(tool_call_id="c9", tool_name="append")])

    monkeypatch.setattr(continuation, "read_child_run", with_open_call)
    model = gated.child_script(answer("must not be asked"))
    await gated.continue_agents()
    assert await gated.recover() == [gated.run_id]

    with pytest.raises(NodeFailed) as stopped:
        await gated.result("@0", "agent", _PROMPT)
    assert (stopped.value.kind, _node(gated).state) == ("indeterminate", WorkflowNodeState.INDETERMINATE)
    assert (model.requests, gated.counting_tool.lines, cards.posted) == ([], ["a"], ["c1", "c2", "c3"])


@pytest.mark.asyncio
async def test_ordinary_subagent_approval_wait_at_a_restart_is_unchanged(gated: WorkflowStack) -> None:
    """A subagent job that is no call of a run ends at the restart as before: its card is denied, its turn not resumed."""
    cards = await _waiting_on_two_cards(gated, decided=False)
    job = gated.node_job("@0")
    # Arranged: the same job without what marks it as a run's call, saved as a subagent's own job is.
    job.adapter["child"] = {**job.adapter["child"], "workflow_run_id": None, "workflow_node_key": None}
    await gated.jobs.save_adapter(job.job_id)

    await gated.kill()

    [ended] = [saved for saved in gated.jobs.retained_jobs() if saved.job_id == job.job_id]
    run = await read_child_run(delegation_child(ended), gated.context.config, gated.context.runtime_paths)
    assert run is not None
    assert (ended.status, run.status, gated.jobs.awaiting_continuation()) == ("interrupted", RunStatus.error, ())
    assert (await cards.decision("c2"), await cards.decision("c3")) == ("denied", "denied")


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
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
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
    await gated.until(lambda: "last" in cards.asked and _node(gated).state is WorkflowNodeState.WAITING)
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
        stopped = await _paused_run(gated)
        assert stopped is not None
        assert stopped.status is RunStatus.cancelled
        assert not stopped.requirements
        assert stopped.child_budget_stop == "stop"
        assert [tool.tool_call_id for tool in stopped.tools or () if tool.never_started] == ["last"]
        run = gated.store.get_run(gated.run_id)
        await settle_agent(gated.engine, run, _node(gated), run.epoch, block=False)
        # A completed delegation may have written too; only no dispatched calls prove cancellation.
        assert _node(gated).state == (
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
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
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
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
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
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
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
async def test_sibling_admission_prices_the_latest_attempt_after_a_model_switch(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A paused turn's saved job can name the pre-switch run even though its latest run owns the approval."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    config = gated.context.config
    _enable_model_switch(gated)
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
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
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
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
async def test_refused_continuation_reconciles_saved_peer_ack(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusal fences new work, not the saved turn's already accepted mail."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="never sent")))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    job = gated.node_job("@0")
    child = replace(delegation_child(job), status="failed")
    paused = await _paused_run(gated)
    assert paused is not None
    recovered = replace(paused, status=RunStatus.error, metadata={WORKFLOW_PEER_ACK_SEQS: [1]})
    monkeypatch.setattr(continuation, "_stopped_turn", AsyncMock(return_value=child))
    monkeypatch.setattr(continuation, "read_child_run", AsyncMock(return_value=recovered))
    admission = AsyncMock(return_value=NodeAdmissionRefusal("Over budget"))
    monkeypatch.setattr(continuation, "workflow_node_admission", admission)

    async def reconcile(retained: DelegationChild, record: RunRecord) -> None:
        admission.assert_awaited_once()
        assert retained is child
        assert record.metadata is not None
        assert record.metadata.pop(WORKFLOW_PEER_ACK_SEQS) == [1]

    with tool_runtime_context(gated.context):
        assert await continuation.continued_subagent_job(job, gated.jobs, reconcile_run=reconcile) == "Over budget"
    assert recovered.metadata == {}


def test_external_execution_is_not_proven_to_be_unstarted() -> None:
    """Waiting for an external tool does not prove it made no changes, even if unconfirmed."""
    tool = ToolExecution(tool_call_id="held", tool_name="append", requires_confirmation=True)
    assert _never_started(tool)
    assert not _never_started(replace(tool, external_execution_required=True))


@pytest.mark.asyncio
async def test_restart_of_external_execution_retains_possible_mutation(gated: WorkflowStack) -> None:
    """The restart diagnostic does not prove a call never ran after its external wait flag is gone."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="external")))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    child = delegation_child(gated.node_job("@0"))
    paused = await _paused_run(gated)
    assert paused is not None
    assert paused.tools is not None
    paused.tools[0] = replace(paused.tools[0], requires_confirmation=False, external_execution_required=True)
    config, paths = gated.context.config, gated.context.runtime_paths
    storage = open_child_storage(config, paths, child_execution_identity(child))
    scope = new_scope_session(session_id=child.session_id, scope=child_scope(child))
    await asyncio.to_thread(storage.save_run, scope, paused, record_usage=False)

    await gated.kill()
    await gated.continue_agents()
    stopped = await _paused_run(gated)
    assert stopped is not None
    assert stopped.tools is not None
    assert not stopped.requirements
    assert stopped.tools[0].result == RESTART_INTERRUPTION_REASON
    assert not stopped.tools[0].never_started
    run = gated.store.get_run(gated.run_id)
    await settle_agent(gated.engine, run, _node(gated), run.epoch, block=False)
    assert _node(gated).state is WorkflowNodeState.INDETERMINATE
    [usage_entry] = gated.tree_usage_entries()
    assert usage_entry["mutating_tool_calls"] == 1


@pytest.mark.asyncio
async def test_sibling_can_exhaust_workflow_while_card_is_open(gated: WorkflowStack) -> None:
    """A real approval is not proof of dispatch; recheck once it is answered, before its tool starts."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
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
    frame = await _paused_run(gated)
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
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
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
async def test_unresumable_held_approval_cancels_the_turn(gated: WorkflowStack) -> None:
    """A held pause without its toolkit owners cannot be resumed or left holding its handle."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="never written")))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    await gated.jobs.save_adapter(gated.node_job("@0").job_id, **{APPROVAL_TOOLKITS_KEY: None})
    await gated.kill()
    await gated.continue_agents()
    assert await cards.decision("held") == "denied"
    assert delegation_child(gated.node_job("@0")).status == "cancelled"
    assert not gated.jobs.awaiting_continuation()
    run = await _paused_run(gated)
    assert run is not None
    assert not run.requirements
    assert run.status is RunStatus.cancelled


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
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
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
