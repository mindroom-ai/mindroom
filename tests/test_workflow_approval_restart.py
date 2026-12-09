"""Tests for an agent of a workflow run that waits for an approval when MindRoom stops.

Level: engine harness (`WorkflowStack`) with the real job runtime, real delegation and the real approval journal; each
agent's model is scripted. A stop is orderly (`restart()`) or a kill (`kill()`), which keeps only what was saved.
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
import pytest_asyncio

from mindroom.approval import manager as approval_manager
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.models import ModelPricing, ToolConfigEntry
from mindroom.delegation import continuation, recovery
from mindroom.delegation.background import delegation_child
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.state import (
    DELEGATION_STATE_KEY,
    WORKFLOW_PROVENANCE_VERSION_KEY,
    DelegationState,
    child_card_id,
    child_execution_identity,
)
from mindroom.event_journal.approval_calls import CallKey, tool_job_run_id
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.event_journal.opening import _event_journal_sqlite_path
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs.models import WorkflowNodeState
from tests.fakes.scripted_model import answer, calls, tool_call, usage
from tests.tool_job_helpers import (
    _JOB_CARD_PRINCIPAL,
    FakeApprovalTransport,
    job_card_decision,
    reserve_job_card,
    wait_for_status,
)
from tests.workflow_helpers import NodeFailed, WorkflowStack, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
    from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
    from mindroom.workflow_runs.models import WorkflowNode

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
    with workflow_stack(tmp_path, extra_tools=("workflow",)) as stack:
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


@pytest.mark.asyncio
async def test_unadmitted_terminal_child_on_approval_resume_is_not_provenance(gated: WorkflowStack) -> None:
    """Resuming a parent can see a terminal child snapshot that never started; handoff must not admit it."""
    config, paths = gated.context.config, gated.context.runtime_paths
    config.agents["watcher"].tools.append(ToolConfigEntry(name="delegate"))
    config.agents["watcher"].delegate_to = ["watcher"]
    config.tool_approval.rules.append(ApprovalRuleConfig(match="run_subagent", action="require_approval"))
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    model = gated.child_script(
        calls(tool_call("run_subagent", "delegate", agent_name="watcher", task="Help.")),
        answer("Done."),
    )
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["delegate"])
    paused = await _paused_run(gated)
    assert paused is not None
    assert paused.tools
    pause_id = paused.tools[0].pause_id
    assert pause_id is not None
    job = gated.node_job("@0")
    parent = delegation_child(job)
    fake_id = uuid4().hex
    retained = replace(
        parent,
        delegation_id=fake_id,
        subagent_id=fake_id,
        run_id=uuid4().hex,
        workflow_run_id=None,
        status="completed",
        result="Retained result.",
        parent_requirement_id=pause_id,
        record_locator={},
        cost_usd=0.0,
    )
    state = DelegationState.from_metadata(paused.metadata)
    assert not state.children
    state.children.append(retained)
    storage = create_session_storage(parent.child_agent_name, config, paths, child_execution_identity(parent))
    assert storage.patch_run_metadata(paused.session_id, paused.run_id, {DELEGATION_STATE_KEY: state.to_dict()})

    await cards.decide(f"{pause_id}:delegate")
    assert await gated.result("@0", "agent", _PROMPT) == "Done."
    assert "Retained result." in str(model.requests[-1].messages)
    assert not await gated.jobs.received_workflow_children(job.job_id, parent.delegation_id)
    row = await gated.jobs.journal.backend.read(
        lambda tx: tx.fetchone(
            "SELECT delegation_id FROM workflow_delegation_provenance WHERE root_job_id = ?",
            (job.job_id,),
        ),
    )
    assert row is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatched", [False, True], ids=["admitted", "mismatched"])
async def test_approval_resume_authenticates_the_parent_of_new_delegations(
    gated: WorkflowStack,
    mismatched: bool,
) -> None:
    """Only the admitted branch, not a different retained attempt claiming its ID, can record new children."""
    config, paths = gated.context.config, gated.context.runtime_paths
    config.agents["watcher"].tools.append(ToolConfigEntry(name="delegate"))
    config.agents["watcher"].delegate_to = ["watcher"]
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    model = gated.child_script(
        calls(tool_call("run_subagent", "delegate", agent_name="watcher", task="Branch.")),
        calls(tool_call("append", "c1", line="a")),
        calls(tool_call("run_subagent", "nested", agent_name="watcher", task="Nested help.")),
        answer("Nested result."),
        answer("Branch done."),
        answer("Done."),
    )
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["c1"])
    paused = await _paused_run(gated)
    assert paused is not None
    job = gated.node_job("@0")
    parent = delegation_child(job)
    state = DelegationState.from_metadata(paused.metadata)
    [branch] = state.children
    assert state.pending_child_id == branch.delegation_id
    [pending] = state.pending_tools
    if mismatched:
        branch_run = await read_child_run(branch, config, paths)
        assert branch_run is not None
        assert branch_run.status is RunStatus.paused
        branch_store = create_session_storage(branch.child_agent_name, config, paths, child_execution_identity(branch))
        session = branch_store.load_session(branch.session_id)
        assert session is not None
        # Use another valid-looking paused attempt and an unused handle while claiming the admitted delegation ID.
        branch.run_id = uuid4().hex
        branch.subagent_id = uuid4().hex
        branch_store.save_run(session, replace(branch_run, run_id=branch.run_id), record_usage=False)
        storage = create_session_storage(parent.child_agent_name, config, paths, child_execution_identity(parent))
        assert storage.patch_run_metadata(paused.session_id, paused.run_id, {DELEGATION_STATE_KEY: state.to_dict()})

    await cards.decide(pending["tool_call_id"])
    assert await gated.result("@0", "agent", _PROMPT) == "Done."
    assert "Nested result." in str(model.requests[-2].messages)
    children = await gated.jobs.journal.backend.read(
        lambda tx: tx.fetchall(
            "SELECT received FROM workflow_delegation_provenance WHERE root_job_id = ? AND parent_delegation_id = ?",
            (job.job_id, branch.delegation_id),
        ),
    )
    assert [bool(row["received"]) for row in children] == ([] if mismatched else [True])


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
@pytest.mark.parametrize("legacy", [False, True], ids=["tracked", "legacy"])
async def test_approval_restart_counts_new_child_usage(gated: WorkflowStack, legacy: bool) -> None:
    """A resumed turn counts its newly received child, even when coverage before the upgrade is incomplete."""
    pricing = ModelPricing(input=1, output=2)
    gated.context.config.models["default"].pricing = pricing
    gated.owner_options.update(extra_tools=("workflow", "delegate"), delegate_to=("watcher",), pricing=pricing)
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "c1", line="a"), metrics=usage(7, 2)))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: _node(gated).state is WorkflowNodeState.WAITING)
    job = gated.node_job("@0")
    parent_id = delegation_child(job).delegation_id
    if legacy:
        job.adapter.pop(WORKFLOW_PROVENANCE_VERSION_KEY)
        await gated.jobs.save_adapter(job.job_id)

    await _stopped(gated, "graceful")
    assert delegation_child(gated.node_job("@0")).delegation_id == parent_id
    gated.child_script(
        calls(tool_call("run_subagent", "delegate", agent_name="watcher", task="Help."), metrics=usage(2, 1)),
        answer("Child done.", usage(17, 2)),
        answer("Done.", usage(1, 1)),
    )
    await cards.decide("c1")
    assert await gated.result("@0", "agent", _PROMPT) == "Done."

    assert len(await gated.jobs.received_workflow_children(job.job_id, parent_id)) == 1
    [entry] = [entry for entry in gated.tree_usage_entries() if "tokens" in entry]
    assert entry["input_tokens"] == 10
    assert entry["tokens"] == usage(27, 6).tokens.to_dict()
    assert entry["cost_unknown"] is legacy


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
