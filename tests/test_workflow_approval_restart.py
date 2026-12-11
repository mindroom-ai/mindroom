"""Tests for an agent of a workflow run that waits for an approval when MindRoom stops.

Level: engine harness (`WorkflowStack`) with the real job runtime, real delegation and the real approval journal; each
agent's model is scripted. A stop is orderly (`restart()`) or a kill (`kill()`), which keeps only what was saved.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.delegation import continuation, recovery
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import NodeAdmissionRefusal
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.state import (
    APPROVAL_TOOLKITS_KEY,
    RESTART_INTERRUPTION_REASON,
    child_execution_identity,
    child_scope,
)
from mindroom.delegation.storage import open_child_storage
from mindroom.history.storage import new_scope_session
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.workflow_constants import WORKFLOW_PEER_ACK_SEQS
from mindroom.workflow_runs.agent_nodes import _never_started, settle_agent
from mindroom.workflow_runs.models import WorkflowNodeState, WorkflowRunState
from tests.fakes.scripted_model import answer, calls, tool_call, usage
from tests.tool_job_helpers import (
    wait_for_status,
)
from tests.workflow_approval_helpers import (
    WorkflowApprovalCards,
    paused_run,
    workflow_approval_stack,  # noqa: F401 - pytest fixture named gated
    workflow_node,
)
from tests.workflow_helpers import (
    NodeFailed,
    WorkflowStack,
)

if TYPE_CHECKING:
    from mindroom.delegation.state import DelegationChild

_PROMPT: dict[str, object] = {"prompt": "Write a, then b and c"}


async def _waiting_on_two_cards(stack: WorkflowStack, *, decided: bool) -> WorkflowApprovalCards:
    """Let the agent write `a` after its approval, then ask for `b` and `c` at once; with *decided*, approve `b`."""
    cards: WorkflowApprovalCards = stack.cards  # type: ignore[attr-defined]
    stack.child_script(
        calls(tool_call("append", "c1", line="a")),
        calls(tool_call("append", "c2", line="b"), tool_call("append", "c3", line="c")),
        answer("sent"),
    )
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: cards.asked == ["c1"])
    await cards.decide("c1")
    await stack.until(lambda: sorted(cards.asked) == ["c1", "c2", "c3"])
    await stack.until(lambda: workflow_node(stack).state is WorkflowNodeState.WAITING)
    if decided:
        await cards.decide("c2")
    return cards


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["graceful", "kill"])
async def test_paused_child_run_survives_a_graceful_restart_and_a_kill(gated: WorkflowStack, stop: str) -> None:
    """Step 0: after either stop the child's run is still paused on its calls, and the cards keep what was decided."""
    cards = await _waiting_on_two_cards(gated, decided=True)

    await (gated.restart() if stop == "graceful" else gated.kill())

    run = await paused_run(gated)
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
    await gated.until(lambda: workflow_node(gated).state is WorkflowNodeState.WAITING)

    assert (cards.posted, cards.saved(), gated.counting_tool.lines) == (["c1", "c2", "c3"], before, ["a"])
    if moment == "before":
        await cards.decide("c2")
    await cards.decide("c3")

    assert await waiting == "sent"
    node, job = workflow_node(gated), gated.node_job("@0")
    assert (node.generation, job.job_id, job.status) == (1, job_id, "completed")
    # The job no longer says it waits for approvals, so a later wait of another kind is not taken for one.
    assert job.adapter.get("wait") is None
    assert (cards.posted, sorted(gated.counting_tool.lines)) == (["c1", "c2", "c3"], ["a", "b", "c"])
    # One more request: the answer after the approved calls. The task was not sent a second time.
    assert (len(gated.models["watcher"].requests), requests) == (1, 2)


@pytest.mark.asyncio
async def test_relaunch_with_a_relaxed_policy_resumes_the_childs_work_timeout(gated: WorkflowStack) -> None:
    """A recovered approval wait ends even when the new policy permits the tool without a new card."""
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    meta = {"timeout": 10.0}
    gated.child_script(calls(tool_call("append", "c1", line="a")))
    await gated.submit("@0", "agent", _PROMPT, meta)
    await gated.until(lambda: cards.asked == ["c1"] and workflow_node(gated).waiting_on == "approval")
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
    await gated.until(lambda: workflow_node(gated).state is WorkflowNodeState.RUNNING)
    node = workflow_node(gated)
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
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "c1", line="a"), metrics=usage(7, 2)), answer("sent", usage(5, 3)))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: workflow_node(gated).state is WorkflowNodeState.WAITING)

    await _stopped(gated, "graceful")
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: workflow_node(gated).state is WorkflowNodeState.WAITING)
    await _stopped(gated, "kill")
    await _stopped(gated, "graceful")
    gated.child_script(answer("sent", usage(5, 3)))
    waiting = asyncio.ensure_future(gated.result("@0", "agent", _PROMPT))
    await gated.until(lambda: workflow_node(gated).state is WorkflowNodeState.WAITING)
    assert (cards.posted, gated.counting_tool.lines) == (["c1"], [])
    await cards.decide("c1")

    assert await waiting == "sent"
    totals = gated.store.usage_summary(gated.run_id).totals
    assert (totals["input_tokens"], totals["output_tokens"], totals["tool_calls"]) == (12, 5, 1)
    assert (gated.counting_tool.lines, workflow_node(gated).generation) == (["a"], 1)


@pytest.mark.asyncio
async def test_stop_of_the_run_ends_an_agent_that_still_waits_to_be_resumed(gated: WorkflowStack) -> None:
    """A run that is cancelled before its waiting agent was resumed ends that agent: its open card is closed."""
    cards = await _waiting_on_two_cards(gated, decided=False)
    await gated.kill()
    job_id = gated.node_job("@0").job_id
    assert [job.job_id for job in gated.jobs.awaiting_continuation()] == [job_id]

    await gated.engine.cancel(gated.run_id, reason="Stopped.")
    await wait_for_status(gated.jobs, job_id, "cancelled")

    saved, run = cards.saved(), await paused_run(gated)
    assert (saved["c2"][1], saved["c3"][1], gated.counting_tool.lines) == ("denied", "denied", ["a"])
    # Only a stop of MindRoom leaves a turn paused: a cancelled agent's turn is over. It had appended its first
    # line, so no resume runs it again without `rerun`.
    ended = (workflow_node(gated).state, run is not None and run.status)
    assert ended == (WorkflowNodeState.INDETERMINATE, RunStatus.cancelled)


@pytest.mark.asyncio
@pytest.mark.parametrize("loses_owner", [False, True], ids=["unattended", "loses-owner-during-admission"])
async def test_job_first_recovery_leaves_an_orphan_reply_approval_untouched(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    loses_owner: bool,
) -> None:
    """A closed reply's job must not dispatch a saved approval before orphan recovery cancels it."""
    root = await gated.start(owner="turn:reply:delivery", max_cost_usd=1.0)
    cards = await _waiting_on_two_cards(gated, decided=True)
    await gated.kill()
    job_id = gated.node_job("@0").job_id
    assert (await cards.decision("c2"), await cards.decision("c3")) == ("approved", None)
    model = gated.child_script(answer("must not run"))
    asked = cards.asked.copy()
    with monkeypatch.context() as patch:
        if loses_owner:
            patch.setattr(gated.engine, "attended", Mock(side_effect=[True, False]))
        await gated.continue_agents()

        assert [job.job_id for job in gated.jobs.awaiting_continuation()] == [job_id]
    assert (cards.asked, gated.counting_tool.lines, model.requests) == (asked, ["a"], [])

    async def reply_closed(agent: str, reply: str, delivery: str) -> bool:
        assert (agent, reply, delivery) == (root.agent_name, "reply", "delivery")
        return False

    assert await gated.maintain(reply_open=reply_closed) == []
    assert gated.store.get_run(root.run_id).state is WorkflowRunState.INTERRUPTED
    await wait_for_status(gated.jobs, job_id, "cancelled")
    assert await cards.decision("c3") == "denied"
    assert (cards.asked, gated.counting_tool.lines, model.requests) == (asked, ["a"], [])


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
    assert (stopped.value.kind, workflow_node(gated).state) == ("indeterminate", WorkflowNodeState.INDETERMINATE)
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


def test_external_execution_is_not_proven_to_be_unstarted() -> None:
    """Waiting for an external tool does not prove it made no changes, even if unconfirmed."""
    tool = ToolExecution(tool_call_id="held", tool_name="append", requires_confirmation=True)
    assert _never_started(tool)
    assert not _never_started(replace(tool, external_execution_required=True))


@pytest.mark.asyncio
async def test_restart_of_external_execution_retains_possible_mutation(gated: WorkflowStack) -> None:
    """The restart diagnostic does not prove a call never ran after its external wait flag is gone."""
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="external")))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    child = delegation_child(gated.node_job("@0"))
    paused = await paused_run(gated)
    assert paused is not None
    assert paused.tools is not None
    paused.tools[0] = replace(paused.tools[0], requires_confirmation=False, external_execution_required=True)
    config, paths = gated.context.config, gated.context.runtime_paths
    storage = open_child_storage(config, paths, child_execution_identity(child))
    scope = new_scope_session(session_id=child.session_id, scope=child_scope(child))
    await asyncio.to_thread(storage.save_run, scope, paused, record_usage=False)

    await gated.kill()
    await gated.continue_agents()
    stopped = await paused_run(gated)
    assert stopped is not None
    assert stopped.tools is not None
    assert not stopped.requirements
    assert stopped.tools[0].result == RESTART_INTERRUPTION_REASON
    assert not stopped.tools[0].never_started
    run = gated.store.get_run(gated.run_id)
    await settle_agent(gated.engine, run, workflow_node(gated), run.epoch, block=False)
    assert workflow_node(gated).state is WorkflowNodeState.INDETERMINATE
    [usage_entry] = gated.tree_usage_entries()
    assert usage_entry["mutating_tool_calls"] == 1


@pytest.mark.asyncio
async def test_unresumable_held_approval_cancels_the_turn(gated: WorkflowStack) -> None:
    """A held pause without its toolkit owners cannot be resumed or left holding its handle."""
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="never written")))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    await gated.jobs.save_adapter(gated.node_job("@0").job_id, **{APPROVAL_TOOLKITS_KEY: None})
    await gated.kill()
    await gated.continue_agents()
    assert await cards.decision("held") == "denied"
    assert delegation_child(gated.node_job("@0")).status == "cancelled"
    assert not gated.jobs.awaiting_continuation()
    run = await paused_run(gated)
    assert run is not None
    assert not run.requirements
    assert run.status is RunStatus.cancelled


@pytest.mark.asyncio
async def test_refused_continuation_reconciles_saved_peer_ack(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusal fences new work, not the saved turn's already accepted mail."""
    cards: WorkflowApprovalCards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="never sent")))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    job = gated.node_job("@0")
    child = replace(delegation_child(job), status="failed")
    paused = await paused_run(gated)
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
