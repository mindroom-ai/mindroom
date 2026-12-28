"""Tests for an agent of a workflow run that waits for an approval when MindRoom stops.

Level: engine harness (`WorkflowStack`) with the real job runtime, real delegation and the real approval journal; each
agent's model is scripted. A stop is orderly (`restart()`) or a kill (`kill()`), which keeps only what was saved.
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from mindroom.approval import manager as approval_manager
from mindroom.budgets.run_budget import lookup_workflow_budget_binding
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.delegation import continuation, recovery
from mindroom.delegation.background import delegation_child
from mindroom.delegation.fork_policy import FORK_POLICY
from mindroom.delegation.lifecycle import child_own_usage, note_child_run_id
from mindroom.delegation.recovery import read_child_run
from mindroom.event_journal.approval_calls import CallKey, tool_job_run_id
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.event_journal.opening import _event_journal_sqlite_path
from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.history.interrupted_replay import stored_turn_input
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_DELEGATION_BEFORE_DISPATCH
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs.models import WorkflowNodeState, WorkflowRunState
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.plugins import publish_hook_plugin
from tests.tool_job_helpers import (
    _JOB_CARD_PRINCIPAL,
    FakeApprovalTransport,
    job_card_decision,
    reserve_job_card,
    wait_for_status,
)
from tests.workflow_fork_helpers import ask, configure_model_switch, fork
from tests.workflow_helpers import NodeFailed, WorkflowStack, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
    from mindroom.config.models import ModelPricing
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild
    from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
    from mindroom.hooks.context import DelegationBeforeDispatchContext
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
    keys: dict[str, str] = field(default_factory=dict)
    """The journal's id of the newest card of each of the child's call ids."""
    transport: FakeApprovalTransport = field(default_factory=FakeApprovalTransport)
    node_key: str = "@0"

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
        if self.keys.get(call_id) != origin.call_id:
            self.keys[call_id] = origin.call_id
            self.posted.append(call_id)
        while (decision := await job_card_decision(self.stack.jobs.journal, origin.run_id, origin.call_id)) is None:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        return decision

    def _call(self, call_id: str) -> tuple[str, str]:
        return tool_job_run_id(self.stack.node_job(self.node_key).job_id), self.keys[call_id]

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
    """A workflow whose append tool requires a real approval decision."""
    async with approval_stack(tmp_path, monkeypatch) as stack:
        yield stack


@asynccontextmanager
async def approval_stack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    pricing: ModelPricing | None = None,
) -> AsyncIterator[WorkflowStack]:
    """Open the real approval and job runtimes with scripted child models."""
    with workflow_stack(
        tmp_path,
        extra_tools=("workflow",),
        other_agents=("helper",),
        delegate_to=("helper",),
        pricing=pricing,
    ) as stack:
        monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
        stack.continues = lambda job: job.kind == "delegation"
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        stack.cards = _Cards(stack)  # type: ignore[attr-defined]
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: stack.cards)  # type: ignore[attr-defined]
        try:
            yield stack
        finally:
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


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["recovers", "shutdown"])
async def test_cold_job_recovery_defers_a_locked_approval_checkpoint(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cancel: bool,
) -> None:
    """Startup cannot admit replay until the runtime has recovered, and can shut down while it waits."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="approved")))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")
    before, job_id = cards.saved(), gated.node_job("@0").job_id
    await gated.kill(recover_jobs=False)

    # Use a fresh managed coordinator, not the harness's pre-registered runtime.
    coordinator = replace(gated.coordinator)
    paths = gated.context.runtime_paths
    error = sqlite3.OperationalError("database is busy")
    error.sqlite_errorcode = sqlite3.SQLITE_BUSY
    locked = Mock(side_effect=error)
    sync_task = asyncio.create_task(coordinator.sync())
    try:
        with monkeypatch.context() as patch:
            patch.setattr(recovery, "probe_child_storage", locked)
            await gated.until(lambda: locked.call_count >= 1)
            coordinator.runtime.changed.set()
            await gated.until(lambda: locked.call_count >= 2)
            assert not sync_task.done()
            assert get_background_runtime(paths) is None
            assert cards.saved() == before
            if cancel:
                sync_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await sync_task
                assert get_background_runtime(paths) is None
                assert cards.saved() == before
                return
        coordinator.runtime.changed.set()
        await asyncio.wait_for(sync_task, timeout=SETTLE_TIMEOUT_SECONDS)
        assert get_background_runtime(paths) is coordinator.runtime
        [job] = coordinator.runtime.awaiting_continuation()
        assert (job.job_id, job.status) == (job_id, "awaiting_approval")
        assert cards.saved() == before
        assert gated.counting_tool.lines == []
    finally:
        sync_task.cancel()
        await asyncio.gather(sync_task, return_exceptions=True)
        await coordinator.stop()


async def _stopped(stack: WorkflowStack, stop: str) -> None:
    """Stop the primary in the way *stop* names and run the next one's passes: the agents' jobs, then the runs."""
    await (stack.restart() if stop == "graceful" else stack.kill())
    await stack.continue_agents()
    # The job that goes on with its paused turn never reads as working: a stop right now finds it waiting again.
    assert stack.node_job("@0").status == "awaiting_approval"
    assert await stack.recover() == [stack.run_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ["admit_node_turn", "node_work_left"])
async def test_cold_continuation_retries_busy_workflow_read(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    read: str,
) -> None:
    """Contention during a continuation pass leaves the approval job pending for the next pass."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="approved")))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")
    await gated.kill()
    job = gated.node_job("@0")
    before = cards.saved()
    busy = sqlite3.OperationalError("database is busy")
    busy.sqlite_errorcode = sqlite3.SQLITE_BUSY

    with monkeypatch.context() as patch:
        patch.setattr(gated.engine, read, AsyncMock(side_effect=[busy]))
        await gated.continue_agents()
    assert gated.jobs.awaiting_continuation() == (job,)
    assert cards.saved() == before

    gated.child_script(answer("sent"))
    await gated.continue_agents()
    await gated.until(lambda: cards.asked == ["held", "held"])
    await cards.decide("held")
    assert await gated.recover() == [gated.run_id]
    assert await gated.result("@0", "agent", _PROMPT) == "sent"
    assert gated.counting_tool.lines == ["approved"]


@pytest.mark.asyncio
async def test_capped_approval_continues_with_readable_unpriced_usage(gated: WorkflowStack) -> None:
    """An unpriced checkpoint does not prevent reopening or executing a capped approval."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="approved"), metrics=usage(400_000, 0)))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")
    paused = await _paused_run(gated)
    assert paused is not None
    assert child_own_usage(paused, gated.context.config) == ((400_000, 0), None, True)

    await _stopped(gated, "graceful")
    gated.child_script(answer("sent"))
    await cards.decide("held")
    assert await gated.result("@0", "agent", _PROMPT) == "sent"
    assert gated.counting_tool.lines == ["approved"]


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
@pytest.mark.parametrize("restart", [False, True], ids=["live", "restart"])
async def test_reused_provider_call_id_needs_its_own_approval(gated: WorkflowStack, restart: bool) -> None:
    """An approval covers the call its card shows, not a later call the provider gave the same id."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(
        calls(tool_call("append", "same", line="shown")),
        calls(tool_call("append", "same", line="other")),
        answer("done"),
    )
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["same"])
    await cards.decide("same")
    await gated.until(lambda: len(cards.asked) == 2)
    await gated.until(lambda: _node(gated).state is WorkflowNodeState.WAITING)
    assert (cards.posted, gated.counting_tool.lines) == (["same", "same"], ["shown"])

    if restart:
        await _stopped(gated, "kill")
        gated.child_script(answer("done"))
        waiting = asyncio.ensure_future(gated.result("@0", "agent", _PROMPT))
        await gated.until(lambda: len(cards.asked) == 3)
        # The restarted turn asks on the card it has.
        assert cards.posted == ["same", "same"]
    else:
        waiting = asyncio.ensure_future(gated.result("@0", "agent", _PROMPT))
    await cards.decide("same", "denied")

    assert await waiting == "done"
    assert gated.counting_tool.lines == ["shown"]


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True], ids=["live-reload", "restart"])
async def test_fork_approval_cannot_resume_on_replaced_endpoint(gated: WorkflowStack, restart: bool) -> None:
    """An approved tool cannot resume a fork on a destination not pinned by its cut."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    cards.node_key = "@3"
    gated.child_script(answer("parent finding"), calls(tool_call("append", "held", line="must not write")))
    prefix: tuple[tuple[str, str, dict[str, object]], ...] = (
        ("@0", "session", {"name": "parent"}),
        ("@1", "turn", {"session": "@0", "turn": 1, "message": "investigate"}),
        ("@2", "session", {"fork": "@0", "turn": 1, "name": "branch"}),
    )
    for key, kind, args in prefix:
        await gated.result(key, kind, args)
    turn: dict[str, object] = {"session": "@2", "turn": 1, "message": "follow up"}
    await gated.submit("@3", "turn", turn)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated, "@3").waiting_on == "approval")
    assert any(m.content == "parent finding" for m in gated.models["watcher"].requests[-1].messages)
    if restart:
        await gated.restart(kill=True)
    gated.context.config.models["default"].host = "https://replacement.example.test"
    model = gated.child_script(answer("must not run"))
    if restart:
        await gated.continue_agents()
        assert await gated.recover() == [gated.run_id]
        for key, kind, args in prefix:
            assert (await gated.submit(key, kind, args)).cached
    await cards.decide("held")

    with pytest.raises(NodeFailed, match="model, persona, tools or worker policy changed"):
        await gated.result("@3", "turn", turn)
    assert not model.requests
    assert not gated.counting_tool.lines


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("changed", "restart", "switch"),
    [(False, False, False), (True, False, False), (True, True, False), (True, False, True)],
    ids=["same-policy", "reload", "restart", "reload-and-switch"],
)
async def test_ordinary_approval_resume_cannot_attest_to_mixed_fork_history(
    gated: WorkflowStack,
    changed: bool,
    restart: bool,
    switch: bool,
) -> None:
    """An ordinary approval still runs, but restoring the old config cannot make mixed history forkable."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    cards.node_key = "@1"
    switch_call = configure_model_switch(gated) if switch else None
    config = live = gated.context.config
    gated.context = replace(gated.context, config_provider=lambda: live)
    gated.child_script(calls(tool_call("append", "held", line="approved")))
    source = {"name": "parent", "model": "default"}
    turn = ask("@0", 1, "Investigate")
    await gated.result("@0", "session", source)
    await gated.submit("@1", "turn", turn)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated, "@1").waiting_on == "approval")
    if restart:
        await gated.restart(kill=True)
        gated.context = replace(gated.context, config_provider=lambda: live)
    durable_checked = False
    if changed:
        live = config.model_copy(deep=True)
        live.models["default"].host = "https://replacement.example.test"

        async def check_durable_evidence() -> None:
            nonlocal durable_checked
            child = delegation_child(gated.node_job("@1"))
            stored = await read_child_run(child, live, gated.context.runtime_paths)
            assert stored is not None
            assert stored.metadata is not None
            assert stored.metadata[FORK_POLICY] is None
            durable_checked = True

        gated.counting_tool.after_effect = check_durable_evidence

    async def restore_original() -> None:
        nonlocal live
        assert (live is not config) == changed
        live = config

    if switch_call is not None:
        gated.child_script([Await(restore_original), *calls(switch_call)], answer("source finding"))
    else:
        gated.child_script([Await(restore_original), *answer("source finding")])
    if restart:
        await gated.continue_agents()
        assert await gated.recover() == [gated.run_id]
        assert (await gated.submit("@0", "session", source)).cached
    await cards.decide("held")
    assert await gated.result("@1", "turn", turn) == "source finding"
    assert gated.counting_tool.lines == ["approved"]
    assert durable_checked == changed
    branch = fork("@0", 1, "branch")
    if changed:
        with pytest.raises(NodeFailed, match="exact session history is unavailable"):
            await gated.result("@2", "session", branch)
    else:
        await gated.result("@2", "session", branch)


@pytest.mark.asyncio
async def test_fork_rechecks_authorized_route_after_approved_model_switch(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An approved switch can finish its predecessor but cannot send history to a newly changed destination."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    cards.node_key = "@3"
    switch = configure_model_switch(gated)
    config = live = gated.context.config
    config.tool_approval.rules.append(ApprovalRuleConfig(match="thread_model", action="require_approval"))
    gated.context = replace(gated.context, config_provider=lambda: live)
    model = gated.child_script(answer("source finding"), calls(switch), answer("replacement finding"))

    async def reload_after_switch(
        child: DelegationChild,
        run_id: str,
        paths: RuntimePaths,
        *,
        model_name: str,
        requested_model_name: str | None = None,
    ) -> None:
        nonlocal live
        await note_child_run_id(child, run_id, paths, model_name=model_name, requested_model_name=requested_model_name)
        if requested_model_name != "alternate":
            return
        assert model_name == "alternate"
        live = config.model_copy(deep=True)
        live.models["alternate"].host = "https://replacement.example.test"

    monkeypatch.setattr("mindroom.ai.note_child_run_id", reload_after_switch)
    await gated.result("@0", "session", {"name": "parent", "model": "default"})
    await gated.result("@1", "turn", ask("@0", 1, "Investigate"))
    await gated.result("@2", "session", fork("@0", 1, "branch"))
    turn = ask("@2", 1, "Follow up")
    await gated.submit("@3", "turn", turn)
    await gated.until(lambda: cards.asked == ["switch"] and _node(gated, "@3").waiting_on == "approval")
    await cards.decide("switch")
    with pytest.raises(NodeFailed, match="model, persona, tools or worker policy changed"):
        await gated.result("@3", "turn", turn)
    assert live is not config
    assert len(model.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_before_replay", [True, False], ids=["reconcile", "reattach"])
async def test_later_fork_ask_can_correct_after_restart(gated: WorkflowStack, finish_before_replay: bool) -> None:
    """Correction must use the branch prefix replayed by this attempt, even if the job comes from the old one."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    cards.node_key = "@4"
    gated.child_script(answer("parent finding"), answer("branch finding"), calls(tool_call("append", "held", line="x")))
    prefix = (
        ("@0", "session", {"name": "parent"}),
        ("@1", "turn", ask("@0", 1, "Investigate")),
        ("@2", "session", fork("@0", 1, "branch")),
        ("@3", "turn", ask("@2", 1, "Extend")),
    )
    for key, kind, args in prefix:
        await gated.result(key, kind, args)
    turn = ask("@2", 2, "Is the finding conclusive?") | {"schema": {"type": "boolean"}}
    await gated.submit("@4", "turn", turn)
    await gated.until(lambda: _node(gated, "@4").waiting_on == "approval")
    original_job = gated.node_job("@4").job_id

    await gated.kill()
    model = gated.child_script(answer("not a boolean"), answer("true"))
    await gated.continue_agents()
    assert await gated.recover() == [gated.run_id]
    for key, kind, args in prefix:
        assert (await gated.submit(key, kind, args)).cached
    assert _node(gated, "@3").attempt == _node(gated, "@2").attempt > _node(gated, "@4").attempt
    if finish_before_replay:
        await cards.decide("held")
        await gated.until(lambda: gated.node_job("@4").status == "completed")
        with pytest.raises(ScriptRuntimeUnavailableError, match="correct"):
            await gated.submit("@4", "turn", turn)
        receipt = await gated.submit("@4", "turn", turn)
    else:
        receipt = await gated.submit("@4", "turn", turn)
        assert receipt.state == "waiting"
        await cards.decide("held")

    assert (await gated.settled(receipt)).result is True
    assert _node(gated, "@4").generation == 1
    assert gated.node_job("@4").job_id != original_job
    assert gated.counting_tool.lines == ["x"]
    _, repair = model.requests
    answers = [message.content for message in repair.messages if message.role == "assistant" and not message.tool_calls]
    assert answers == ["parent finding", "branch finding", "not a boolean"]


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


@pytest.mark.asyncio
async def test_job_first_recovery_waits_for_reply_owner(gated: WorkflowStack) -> None:
    """Even an approved tool cannot resume before the reply that owns its workflow."""
    root = await gated.start(owner="turn:reply:delivery", max_cost_usd=1.0)
    cards = await _waiting_on_two_cards(gated, decided=True)
    await gated.kill()
    job_id = gated.node_job("@0").job_id
    before = cards.asked.copy()
    model = gated.child_script(answer("must not run"))
    await gated.continue_agents()

    assert [job.job_id for job in gated.jobs.awaiting_continuation()] == [job_id]
    assert lookup_workflow_budget_binding(root.run_id) is None
    assert await cards.decision("c3") is None
    assert (cards.asked, gated.counting_tool.lines, model.requests) == (before, ["a"], [])

    async def reply_closed(agent: str, reply: str, delivery: str) -> bool:
        assert (agent, reply, delivery) == (root.agent_name, "reply", "delivery")
        return False

    assert await gated.maintain(reply_open=reply_closed) == []
    assert gated.store.get_run(root.run_id).state is WorkflowRunState.INTERRUPTED
    await gated.until(lambda: gated.node_job("@0").status in TERMINAL_STATUSES)
    assert gated.node_job("@0").status == "cancelled"
    assert await cards.decision("c3") == "denied"


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_policy_refusal_after_approval_settles_the_paused_child(gated: WorkflowStack, restart: bool) -> None:
    """Recovery only restores the wait; one gate sees the actual prompt before approved work goes to the child."""
    seen: list[tuple[str, str, str]] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def refuse_resume(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append((ctx.operation, ctx.task, ctx.grant))
        if ctx.operation == "continue":
            ctx.deny("Workflow resume denied by policy.")

    publish_hook_plugin(gated.context.config, gated.context.runtime_paths, "resume-policy", [refuse_resume])
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    model = gated.child_script(calls(tool_call("append", "held", line="must not write")))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")
    paused = await _paused_run(gated)
    assert paused is not None
    prompt = stored_turn_input(paused.messages).prompt_text
    assert prompt is not None
    if restart:
        await gated.kill()
        publish_hook_plugin(gated.context.config, gated.context.runtime_paths, "resume-policy", [refuse_resume])
        await gated.continue_agents()
        assert await gated.recover() == [gated.run_id]
    assert seen == [("start", _PROMPT["prompt"], "workflow")]
    await cards.decide("held")
    with pytest.raises(NodeFailed, match="Workflow resume denied by policy") as refused:
        await gated.result("@0", "agent", _PROMPT)
    assert (refused.value.kind, _node(gated).state) == ("failed", WorkflowNodeState.FAILED)

    assert seen == [("start", _PROMPT["prompt"], "workflow"), ("continue", prompt, "workflow")]
    record = await _paused_run(gated)
    assert record is not None
    assert record.status is RunStatus.error
    [tool] = record.tools or ()
    assert tool.never_started
    assert len(model.requests) == 1
    assert not gated.counting_tool.lines


@pytest.mark.asyncio
async def test_empty_workflow_policy_denial_does_not_dispatch(gated: WorkflowStack) -> None:
    """A denial is terminal even when the policy has no custom reason."""

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def policy(ctx: DelegationBeforeDispatchContext) -> None:
        ctx.deny("")

    publish_hook_plugin(gated.context.config, gated.context.runtime_paths, "empty-denial", [policy])
    model = gated.child_script(answer("must not run"))
    with pytest.raises(NodeFailed, match="Delegation denied by policy"):
        await gated.result("@0", "agent", _PROMPT)
    assert not model.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("leg", "restart_while_paused"),
    [("correction", False), ("continuation", False), ("continuation", True)],
    ids=["correction", "continuation", "recovered-continuation"],
)
async def test_policy_on_approval_resume_sees_the_prompt_of_the_paused_leg(
    gated: WorkflowStack,
    leg: str,
    restart_while_paused: bool,
) -> None:
    """Both policy and a switched model see the current leg's input, even after a restart during approval."""
    seen: list[tuple[str, str]] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def policy(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append((ctx.operation, ctx.task))

    def publish() -> None:
        publish_hook_plugin(gated.context.config, gated.context.runtime_paths, "prompt-policy", [policy])

    publish()
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    request = _PROMPT | {"schema": {"type": "boolean"}} if leg == "correction" else _PROMPT
    gated_call = calls(tool_call("append", "held", line="approved"))
    final = "true" if leg == "correction" else "done"
    if leg == "correction":
        model = gated.child_script(
            answer("not a boolean"),
            gated_call,
            calls(configure_model_switch(gated)),
            answer(final),
        )
        await gated.submit("@0", "agent", request)
    else:
        # A settled tool receipt makes recovery send a continuation note instead of simply resending the task.
        model = gated.child_script(
            calls(tool_call("append", "earlier", line="before restart")),
            [Await(asyncio.Event().wait), *answer("never")],
        )
        await gated.submit("@0", "agent", request)
        await gated.until(lambda: cards.asked == ["earlier"])
        await cards.decide("earlier")
        await gated.until(lambda: len(model.requests) == 2)
        cards.asked.clear()
        await gated.restart()
        publish()
        model = gated.child_script(gated_call, calls(configure_model_switch(gated)), answer(final))
        await gated.continue_agents()
        assert await gated.recover() == [gated.run_id]
    await gated.until(lambda: cards.asked == ["held"])
    initial, latest = seen[0], seen[-1]
    # The first approval in the continuation case ran before restart on the original prompt.
    before_resume = seen.copy()
    assert len(before_resume) == (2 if leg == "correction" else 3)
    assert initial[0] == "start"
    assert latest[0] == "continue"
    assert initial[1] != latest[1]
    paused = await _paused_run(gated)
    assert paused is not None
    prompt = stored_turn_input(paused.messages).prompt_text
    assert prompt is not None
    assert latest[1] in prompt
    if restart_while_paused:
        await gated.restart()
        publish()
        model = gated.child_script(calls(configure_model_switch(gated)), answer(final))
        await gated.continue_agents()
        assert await gated.recover() == [gated.run_id]
    await cards.decide("held")
    assert await gated.result("@0", "agent", request) == (True if leg == "correction" else final)
    assert seen == [*before_resume, ("continue", prompt), ("continue", prompt)]
    [switched_prompt] = [
        message.get_content_string()
        for message in model.requests[-1].messages
        if message.role == "user" and not message.from_history and latest[1] in message.get_content_string()
    ]
    assert switched_prompt == prompt
    assert gated.counting_tool.lines == (["approved"] if leg == "correction" else ["before restart", "approved"])
