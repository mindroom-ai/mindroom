"""Tests for a run inside a run, and for a script's `tool()` calls that start agents or runs.

Level: engine harness (`WorkflowStack`) with the real broker, the real job runtime and scripted agents.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing, contextmanager, suppress
from dataclasses import asdict
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from mindroom.approval.tool_approval import ToolApprovalDecision
from mindroom.budgets.run_budget import RunCostBudget, lookup_workflow_budget_binding, run_cost_budget_scope
from mindroom.cancellation import request_task_cancel
from mindroom.config.models import ModelPricing
from mindroom.custom_tools.attachment_helpers import resolve_context_thread_id
from mindroom.custom_tools.workflow import WorkflowTools
from mindroom.delegation.background import delegation_child
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.delegation.state import SubagentPersona
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError, ScriptToolBroker, drain_script_tool_cleanup
from mindroom.script_runs.manager import ScriptRuntimeNotReadyError
from mindroom.script_runs.models import ScriptCallState, ScriptRunState
from mindroom.script_runs.reasons import MAX_RUNTIME_EXCEEDED, OWNER_AGENT_REMOVED, PLUGIN_TOOLS_CHANGED
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.workflow_runs import agent_nodes
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs import nodes as nodes_module
from mindroom.workflow_runs.limits import WorkflowLimits, receive_workflow_attempt_cost, run_usage
from mindroom.workflow_runs.models import LIVE_RUN_STATES, WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.recovery import recover_runs
from mindroom.workflow_runs.replay import CALLING_NODE, RUN_ENDED
from mindroom.workflow_runs.store import WorkflowRunStoreError
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.tool_job_helpers import wait_for_status
from tests.workflow_helpers import NodeFailed, WorkflowStack, set_run, tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun

_PROMPT = {"prompt": "Run the nested workflow."}
_SOURCE = "def main(args):\n    return 'nested'\n"
_START = tool_call("workflow_write", "c1", action="start", source=_SOURCE, args={"n": 1})
_RUNNING, _COMPLETED, _CANCELLED = WorkflowNodeState.RUNNING, WorkflowNodeState.COMPLETED, WorkflowNodeState.CANCELLED


async def _opened(stack: WorkflowStack, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
    monkeypatch.setattr(agent_nodes, "RECHECK_SECONDS", 0.05)
    # As the job coordinator rules in production: a restart keeps the jobs of agents to continue them.
    stack.continues = lambda job: job.kind == "delegation"
    await stack.open_jobs()
    stack.script_agents(monkeypatch)
    yield stack
    await stack.close()


@pytest_asyncio.fixture
async def stack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_database: ResolvedStoreDatabase,
) -> AsyncIterator[WorkflowStack]:
    """The harness with the real job runtime and scripted agents on a priced model; no tool asks for an approval."""
    with workflow_stack(
        tmp_path,
        database=workflow_database,
        extra_tools=("workflow",),
        require_approval=(),
        other_agents=("helper",),
        delegate_to=("helper",),
        pricing=ModelPricing(input=1, output=2),
    ) as stack:
        async for opened in _opened(stack, monkeypatch):
            yield opened


@pytest_asyncio.fixture
async def gated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_database: ResolvedStoreDatabase,
) -> AsyncIterator[WorkflowStack]:
    """The same harness, whose operator asks before an agent or a run is started, and whose owner may delegate."""
    asks = ("run_subagent", "workflow_write")
    options = {"other_agents": ("helper",), "delegate_to": ("helper",), "require_approval": asks}
    with workflow_stack(tmp_path, database=workflow_database, extra_tools=("workflow",), **options) as stack:
        async for opened in _opened(stack, monkeypatch):
            yield opened


async def _nested(
    stack: WorkflowStack,
    parent: str,
    state: WorkflowRunState = WorkflowRunState.RUNNING,
) -> WorkflowRun:
    """Wait until the run *parent* has one run inside it in the given state, and return that run."""
    await stack.until(lambda: [run.state for run in stack.store.child_runs(parent)] == [state])
    return stack.store.child_runs(parent)[0]


async def _report(stack: WorkflowStack, run_id: str, result: object, *, error: str | None = None) -> None:
    """Let the script report or raise, and leave the stack on the run it was on."""
    parent, stack.run_id = stack.run_id, run_id
    try:
        await stack.finish_attempt(result=result, error=error)
    finally:
        stack.run_id = parent


def _group(stack: WorkflowStack, child: WorkflowRun) -> WorkflowNode:
    """Return the node that shows the nested run *child* under the call that started it."""
    node = stack.store.get_node(str(child.parent_run_id), f"{child.parent_node_key}/{child.run_id}")
    assert node is not None
    return node


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [None, "The nested script raised."], ids=["completed", "failed"])
async def test_agent_starts_a_nested_run_inline_and_gets_its_report(stack: WorkflowStack, error: str | None) -> None:
    """An agent's `workflow(action="start", ...)` waits for a run of its own inside the agent's run, and returns that run's report.

    The nested run has its own limit, so a parent that works on one call at a time does not wait for itself, and it
    is no top-level run, so the requester's limit of those does not refuse it.
    """
    for _ in range(7):
        stack.reserve()
    await stack.start(max_concurrent=1)
    parent = stack.run_id
    model = stack.child_script(calls(_START), answer("done"))

    receipt = await stack.submit("@0", "agent", _PROMPT)
    child = await _nested(stack, parent)

    assert (child.parent_run_id, child.parent_node_key, child.depth, child.max_concurrent) == (parent, "@0", 1, 16)
    assert str(child.origin_job_id).startswith("nested:")
    group = _group(stack, child)
    assert (group.kind, group.lane, group.state, group.links) == (
        "group",
        "@0",
        _RUNNING,
        {
            "child_run_id": child.run_id,
            "parent_generation": "1",
            "parent_delegation_id": delegation_child(stack.node_job("@0")).delegation_id,
        },
    )
    assert group.handle is not None
    assert (group.handle.kind, group.handle.ref) == ("run", child.run_id)
    active = json.loads(await stack.call("workflow_read", action="get", run_id=parent, nodes="active"))
    assert [node["links"]["child_run_id"] for node in active["nodes"] if node["kind"] == "group"] == [child.run_id]
    await _report(stack, child.run_id, None if error else "the nested report", error=error)
    assert (await stack.settled(receipt)).result == "done"
    assert (error or "the nested report") in str(model.requests[1].messages[-1].content)
    assert _group(stack, child).state is (WorkflowNodeState.FAILED if error else _COMPLETED)
    await stack.finish_attempt("the outer report")
    assert await stack.engine.delivery(stack.store.get_run(parent)) == "the outer report"
    ended = json.loads(await stack.call("workflow_read", action="get", run_id=parent, nodes="all"))
    assert ended["counts"] == {"completed": 1}
    assert [node["links"]["child_run_id"] for node in ended["nodes"] if node["kind"] == "group"] == [child.run_id]
    failed = json.loads(await stack.call("workflow_read", action="get", run_id=parent, nodes="failed"))
    assert failed["failed"] == []
    assert [node["id"] for node in failed["nodes"]] == ([f"n{group.seq}"] if error else [])


_OWN_RUN = "A call of a run cannot cancel that run or one it is inside. Return from main() or raise to end the script."


@pytest.mark.asyncio
async def test_a_run_s_own_call_cannot_cancel_it_or_a_run_around_it(stack: WorkflowStack) -> None:
    """The end of a run waits for its calls to stop, so a call that asked for it would wait for itself.

    Refused for the script's own `tool()` call, for the script of a run inside, and for an agent of the run.
    """
    await stack.start()
    parent = stack.run_id
    with pytest.raises(NodeFailed) as refused:
        await asyncio.wait_for(
            stack.result("@0", "tool", tool_args("workflow", "workflow_write", action="cancel", run_id=parent)),
            5,
        )
    assert (refused.value.kind, str(refused.value).startswith(_OWN_RUN)) == ("indeterminate", True)

    await stack.submit("@1", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
    child = await _nested(stack, parent)
    stack.run_id = child.run_id
    with pytest.raises(NodeFailed) as refused:
        await asyncio.wait_for(
            stack.result("@0", "tool", tool_args("workflow", "workflow_write", action="cancel", run_id=parent)),
            5,
        )
    assert str(refused.value).startswith(_OWN_RUN)

    stack.run_id = parent
    model = stack.child_script(calls(tool_call("workflow_write", "c1", action="cancel", run_id=parent)), answer("done"))
    assert await asyncio.wait_for(stack.result("@2", "agent", _PROMPT), 10) == "done"
    assert _OWN_RUN in str(model.requests[1].messages[-1].content)
    assert [stack.store.get_run(run_id).state for run_id in (parent, child.run_id)] == [WorkflowRunState.RUNNING] * 2
    # A run inside may still be cancelled from the run around it.
    stopped = await stack.result(
        "@3",
        "tool",
        tool_args("workflow", "workflow_write", action="cancel", run_id=child.run_id),
    )
    assert (child.run_id in str(stopped), stack.store.get_run(child.run_id).state) == (True, WorkflowRunState.CANCELLED)


@contextmanager
def _script_workflow_tool(stack: WorkflowStack, run_id: str) -> Iterator[WorkflowTools]:
    """Invoke the workflow tool with a script node's calling context."""
    token = CALLING_NODE.set((run_id, "@0", 1))
    try:
        with tool_runtime_context(stack.context):
            yield WorkflowTools(stack.context.config)
    finally:
        CALLING_NODE.reset(token)


@pytest.mark.asyncio
async def test_surviving_nested_resume_cannot_reopen_its_owner(stack: WorkflowStack) -> None:
    """A surviving inline resume cannot take ownership of the terminal run that called it."""
    parent = await stack.start(_SOURCE, owner="inline:original")
    await stack.finish_attempt("Original report")
    ended = stack.store.get_run(parent.run_id)
    child = await stack.start(_SOURCE, owner=f"nested-caller:{parent.run_id}:inline:child")

    with _script_workflow_tool(stack, child.run_id) as tool:
        resume = asyncio.create_task(tool.workflow_write(action="resume", run_id=parent.run_id))
    try:
        await stack.until(lambda: resume.done() or stack.store.get_run(parent.run_id).owner != ended.owner)
        assert stack.store.get_run(parent.run_id) == ended
        with pytest.raises(WorkflowRunStoreError, match="cannot resume"):
            await resume
    finally:
        if not resume.done():
            # On regression, abandon the waiter without asking it to stop the cycle it just wrote.
            request_task_cancel(resume, process_shutdown=True)
            with suppress(asyncio.CancelledError):
                await resume


@pytest.mark.asyncio
@pytest.mark.parametrize("via_tool", [False, True], ids=["stop-cycle", "cancel-unrelated"])
async def test_cancel_with_persisted_cyclic_owners(stack: WorkflowStack, via_tool: bool) -> None:
    """Both cancellation paths terminate on a cycle left by an older process."""
    first = stack.reserve()
    second = stack.reserve(owner=f"nested-caller:{first.run_id}:inline:second")
    set_run(stack.store, first.run_id, owner=f"nested-caller:{second.run_id}:inline:first")

    if via_tool:
        unrelated = stack.reserve()
        with _script_workflow_tool(stack, first.run_id) as tool:
            stopped = await asyncio.wait_for(tool.workflow_write(action="cancel", run_id=unrelated.run_id), 5)
        assert json.loads(stopped) == {"run_id": unrelated.run_id, "status": "cancelled"}
        expected = WorkflowRunState.STARTING
    else:
        stop = asyncio.create_task(stack.engine.cancel(first.run_id, reason="Stopped."))
        done, _ = await asyncio.wait((stop,), timeout=5)
        if not done:
            # Sever the cycle for teardown instead of cancelling an unbounded chain of gathers.
            set_run(stack.store, first.run_id, owner=None)
        await stop
        assert done, "Stopping cyclic owners did not finish."
        expected = WorkflowRunState.CANCELLED
    assert [stack.store.get_run(run.run_id).state for run in (first, second)] == [expected, expected]


def _lock_at_each_stop(stack: WorkflowStack, parent: str, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool]]:
    """Return a list that gets, for each stop of a run that still runs, whether the lock of *parent* is held then."""
    lock, cancel, locked = stack.engine.condition(parent), stack.engine.cancel, []

    async def recorded(run_id: str, **how: Any) -> WorkflowRun:  # noqa: ANN401 - as the engine's `cancel`.
        if stack.store.get_run(run_id).state is WorkflowRunState.RUNNING:
            locked.append((run_id, lock.locked()))
        return await cancel(run_id, **how)

    monkeypatch.setattr(stack.engine, "cancel", recorded)
    return locked


@pytest.mark.asyncio
async def test_stop_of_the_parent_cancels_the_nested_run(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run inside a run does not outlive it: the stop of the parent ends the nested run and its group."""
    await stack.start()
    parent = stack.run_id
    stack.child_script(calls(_START), answer("never"))
    await stack.submit("@0", "agent", _PROMPT)
    child = await _nested(stack, parent)
    locked = _lock_at_each_stop(stack, parent, monkeypatch)

    await stack.engine.cancel(parent, reason="Stopped.")

    await stack.until(lambda: stack.store.get_run(child.run_id).state is WorkflowRunState.CANCELLED)
    # The nested run is stopped while nothing holds the lock of the run around it, also by the agent that waits for it.
    assert (_group(stack, child).state, set(locked)) == (_CANCELLED, {(parent, False), (child.run_id, False)})


@pytest.mark.asyncio
async def test_stop_of_the_parent_cancels_a_nested_run_nobody_waits_for(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a restart no call waits for the nested run yet: the stop of the parent still reaches it, without its lock."""
    await stack.start()
    parent = stack.run_id
    stack.child_script(calls(_START), answer("never"))
    await stack.submit("@0", "agent", _PROMPT)
    child = await _nested(stack, parent)
    await stack.restart()
    assert set(await stack.recover()) == {parent, child.run_id}
    assert not stack.engine.attended(child.owner)
    locked = _lock_at_each_stop(stack, parent, monkeypatch)

    await stack.engine.cancel(parent, reason="Stopped.")

    assert stack.store.get_run(child.run_id).state is WorkflowRunState.CANCELLED
    assert locked == [(parent, False), (child.run_id, False)]


@pytest.mark.asyncio
async def test_orphan_reply_reservation_never_starts_in_recovery(stack: WorkflowStack) -> None:
    """The maintenance pass cannot launch a reply's reservation as unattended background work."""
    orphan = stack.reserve(_SOURCE, {"text": "answer"}, owner="turn:reply:delivery")
    assert await stack.maintain() == []
    assert stack.store.get_run(orphan.run_id).state is WorkflowRunState.INTERRUPTED
    assert stack.scripts.launched == []


@pytest.mark.asyncio
@pytest.mark.parametrize("open_reply", [True, False], ids=["reclaimable", "orphaned"])
async def test_recovery_does_not_launch_a_nested_run_of_an_unattended_reply(
    stack: WorkflowStack,
    open_reply: bool,
) -> None:
    """Only a reclaimable reply keeps both runs resumable; maintenance itself never launches them."""
    root = stack.reserve(_SOURCE, owner="turn:reply:$delivery:example.org")
    await stack.engine.launch(root.run_id, stack.context)
    stack.child_script(calls(_START), answer("never"))
    await stack.submit("@0", "agent", _PROMPT)
    child = await _nested(stack, root.run_id)

    async def reply_open(entity: str, reply_id: str, delivery_id: str) -> bool:
        assert (entity, reply_id, delivery_id) == (root.agent_name, "reply", "$delivery:example.org")
        return open_reply

    await stack.restart()
    assert await stack.maintain(reply_open=reply_open) == []
    assert stack.scripts.launched == []
    nested = stack.store.get_run(child.run_id)
    parent = stack.store.get_run(root.run_id)
    assert nested.attempt == parent.attempt == 1
    if open_reply:
        assert nested.state is parent.state is WorkflowRunState.STARTING
    else:
        assert parent.state is WorkflowRunState.INTERRUPTED
        assert nested.state not in LIVE_RUN_STATES


async def _resume_nested_child(stack: WorkflowStack, root: WorkflowRun) -> WorkflowRun:
    """Start, finish, and resume a child inline so its original group is already complete."""
    start = tool_args("workflow", "workflow_write", action="start", source=_SOURCE)
    started = await stack.submit("@0", "tool", start)
    child = await _nested(stack, root.run_id)
    await _report(stack, child.run_id, "Original child report")
    assert (await stack.settled(started)).state == "completed"
    assert _group(stack, child).state is _COMPLETED

    resume = tool_args("workflow", "workflow_write", action="resume", run_id=child.run_id)
    await stack.submit("@1", "tool", resume)
    await stack.until(lambda: stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING)
    resumed = stack.store.get_run(child.run_id)
    assert resumed.attempt == 2
    assert (resumed.owner or "").startswith(f"nested-caller:{root.run_id}:")
    return resumed


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_root_first", [True, False], ids=["root-finishes-first", "root-paused"])
async def test_one_recovery_pass_stops_an_explicitly_resumed_child_of_an_orphan_reply(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    finish_root_first: bool,
) -> None:
    """The root stops the resumed child by owner in one pass, despite the original group already being complete."""
    root = await stack.start(_SOURCE, owner="turn:reply:delivery", created_at="2100-01-01T00:00:00Z")
    child = await _resume_nested_child(stack, root)

    # Recovery visits newest first, so this unrelated reply runs either between root and child or last.
    probe_date = "2099-01-01T00:00:00Z" if finish_root_first else "2000-01-01T00:00:00Z"
    stack.reserve(owner="turn:probe:delivery", created_at=probe_date)
    await stack.restart(kill=True)
    release_root, root_finished = asyncio.Event(), asyncio.Event()
    cancel = stack.engine.cancel
    stops: list[tuple[str, WorkflowRunState, str]] = []

    async def recorded(
        run_id: str,
        *,
        state: WorkflowRunState = WorkflowRunState.CANCELLED,
        reason: str,
        **fence: Any,  # noqa: ANN401 - forwards to cancel
    ) -> WorkflowRun:
        stops.append((run_id, state, reason))
        if run_id == root.run_id:
            await release_root.wait()
            try:
                return await cancel(run_id, state=state, reason=reason, **fence)
            finally:
                root_finished.set()
        if run_id == child.run_id and fence.get("epoch") is not None:
            # If recovery tries to stop the child itself, keep it live until the owner's cleanup finds it too.
            await root_finished.wait()
        return await cancel(run_id, state=state, reason=reason, **fence)

    monkeypatch.setattr(stack.engine, "cancel", recorded)

    async def reply_closed(entity: str, reply_id: str, delivery_id: str) -> bool:
        assert (entity, delivery_id) == (root.agent_name, "delivery")
        if reply_id == "probe":
            # For the last probe, this only wakes the root once the pass yields to its final gather.
            release_root.set()
            if finish_root_first:
                await root_finished.wait()
            return True
        assert reply_id == "reply"
        return False

    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            assert await stack.maintain(reply_open=reply_closed) == []
    finally:
        release_root.set()
    assert stack.store.get_run(root.run_id).state is WorkflowRunState.INTERRUPTED
    saved = stack.store.get_run(child.run_id)
    assert (saved.state, saved.error) == (WorkflowRunState.CANCELLED, RUN_ENDED)
    child_stops = [stop for stop in stops if stop[0] == child.run_id]
    assert child_stops == [(child.run_id, WorkflowRunState.CANCELLED, RUN_ENDED)]


@pytest.mark.asyncio
@pytest.mark.parametrize("root_terminal", [False, True], ids=["orphan-reply", "terminal-owner"])
async def test_recovery_stops_nested_child_whose_attempt_was_pruned(stack: WorkflowStack, root_terminal: bool) -> None:
    """A pruned attempt must not strand a resumed child or block its owner's cleanup."""
    root = await stack.start(_SOURCE, owner="turn:reply:delivery")
    child = await _resume_nested_child(stack, root)
    await stack.restart()
    assert child.script_run_id is not None
    attempt = stack.script_store.get_run(child.script_run_id)
    assert attempt.finished_at is not None
    assert stack.script_store.prune_terminal_run(attempt.run_id, finished_before=attempt.finished_at)
    if root_terminal:
        set_run(stack.store, root.run_id, state=WorkflowRunState.COMPLETED)

    async def reply_closed(_entity: str, _reply_id: str, _delivery_id: str) -> bool:
        return False

    assert await stack.maintain(reply_open=reply_closed) == []
    expected_root = WorkflowRunState.COMPLETED if root_terminal else WorkflowRunState.INTERRUPTED
    assert stack.store.get_run(root.run_id).state is expected_root
    saved = stack.store.get_run(child.run_id)
    assert (saved.state, saved.error) == (WorkflowRunState.INTERRUPTED, "The record of the run's attempt is gone.")
    assert stack.store.list_runs(include_finished=False) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("open_reply", [True, False], ids=["terminal-root", "terminal-intermediate-owner"])
async def test_recovery_stops_a_surviving_child_of_a_terminal_reply_owner(
    stack: WorkflowStack,
    open_reply: bool,
) -> None:
    """Neither an open reply nor a live root across a terminal owner can keep the child alive."""
    root = stack.reserve(owner="turn:reply:delivery")
    owner = root if open_reply else stack.reserve(owner="nested:middle", parent_run_id=root.run_id)
    child = stack.reserve(owner="nested:child", parent_run_id=owner.run_id)
    set_run(stack.store, owner.run_id, state=WorkflowRunState.COMPLETED)

    async def reply_open(_entity: str, _reply_id: str, _delivery_id: str) -> bool:
        return open_reply

    assert await stack.maintain(reply_open=reply_open) == []
    assert stack.store.get_run(owner.run_id).state is WorkflowRunState.COMPLETED
    if not open_reply:
        assert stack.store.get_run(root.run_id).state is WorkflowRunState.INTERRUPTED
    saved = stack.store.get_run(child.run_id)
    assert (saved.state, saved.error) == (WorkflowRunState.CANCELLED, RUN_ENDED)


@pytest.mark.asyncio
async def test_recovery_stops_descendants_of_a_terminal_reply_owner_once(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live parent below a terminal reply owner stops its own child."""
    root = stack.reserve(owner="turn:reply:delivery")
    parent = stack.reserve(owner="nested:middle", parent_run_id=root.run_id)
    child = stack.reserve(owner="nested:child", parent_run_id=parent.run_id)
    set_run(stack.store, root.run_id, state=WorkflowRunState.COMPLETED)
    stack.reserve(owner="turn:probe:delivery", created_at="2000-01-01T00:00:00Z")

    release_parent, parent_finished = asyncio.Event(), asyncio.Event()
    cancel = stack.engine.cancel
    stops: list[tuple[str, WorkflowRunState, str]] = []

    async def recorded(
        run_id: str,
        *,
        state: WorkflowRunState = WorkflowRunState.CANCELLED,
        reason: str,
        **fence: Any,  # noqa: ANN401 - forwards to cancel
    ) -> WorkflowRun:
        stops.append((run_id, state, reason))
        if run_id == child.run_id and fence.get("epoch") is not None:
            # A direct recovery stop must leave the child live for the parent's recursive cleanup.
            await parent_finished.wait()
        if run_id != parent.run_id:
            return await cancel(run_id, state=state, reason=reason, **fence)
        await release_parent.wait()
        try:
            return await cancel(run_id, state=state, reason=reason, **fence)
        finally:
            parent_finished.set()

    monkeypatch.setattr(stack.engine, "cancel", recorded)

    async def reply_open(_entity: str, reply_id: str, _delivery_id: str) -> bool:
        # Keep the parent live until recovery has visited the child and reached the older probe.
        if reply_id == "probe":
            release_parent.set()
        return True

    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            assert await stack.maintain(reply_open=reply_open) == []
    finally:
        release_parent.set()
    for run in (parent, child):
        saved = stack.store.get_run(run.run_id)
        assert (saved.state, saved.error) == (WorkflowRunState.CANCELLED, RUN_ENDED)
    child_stops = [stop for stop in stops if stop[0] == child.run_id]
    assert child_stops == [(child.run_id, WorkflowRunState.CANCELLED, RUN_ENDED)]


@pytest.mark.asyncio
async def test_maintenance_leaves_a_nested_run_resumed_as_a_separate_job(stack: WorkflowStack) -> None:
    """A later explicit resume owns the run, regardless of its historical parent."""
    root = await stack.start(_SOURCE, owner="turn:reply:delivery")
    call = await stack.submit("@0", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
    child = await _nested(stack, root.run_id)
    await _report(stack, child.run_id, None, error="Nested script failed.")
    await stack.settled(call)
    assert stack.store.get_run(child.run_id).state is WorkflowRunState.FAILED
    await stack.finish_attempt("Reply finished.")
    assert stack.store.get_run(root.run_id).state is WorkflowRunState.COMPLETED

    job = json.loads(await stack.call("workflow_write", action="resume", run_id=child.run_id))
    await stack.until(lambda: stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING)
    resumed = stack.store.get_run(child.run_id)
    assert resumed.owner == resumed.job_id == job["job_id"]
    assert resumed.parent_run_id == root.run_id
    assert await stack.maintain() == []
    assert stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING
    await _report(stack, child.run_id, "Resumed child finished.")


@pytest.mark.asyncio
async def test_nested_run_cost_is_in_the_parent_total_once(stack: WorkflowStack) -> None:
    """What the agents of a nested run cost is in the parent's sums once, and in no agent's own cost."""
    await stack.start()
    parent = stack.run_id
    ten_cents = usage(100_000, 0)
    stack.child_script(calls(_START, metrics=ten_cents), answer("inside", usage(300_000, 0)), answer("done", ten_cents))
    receipt = await stack.submit("@0", "agent", _PROMPT)
    child = await _nested(stack, parent)
    stack.run_id = child.run_id
    assert await stack.result("@0", "agent", {"prompt": "Work inside."}) == "inside"
    stack.run_id = parent
    await _report(stack, child.run_id, "the nested report")
    assert (await stack.settled(receipt)).result == "done"

    inner, outer = run_usage(stack.store, child.run_id), run_usage(stack.store, parent)

    assert (inner["cost_usd"], outer["cost_usd"]) == (pytest.approx(0.30), pytest.approx(0.50))
    assert (outer["attempt_cost_usd"], outer["input_tokens"]) == (pytest.approx(0.50), 500_000)
    assert stack.store.usage_summary(parent).totals["cost_usd"] == pytest.approx(0.20)
    agent = delegation_child(stack.node_job("@0"))
    assert agent is not None
    assert agent.subagents_cost_usd is None  # The nested workflow is not an agent receipt.
    # The nested run is part of the attempt that started it: the next attempt of the outer run has spent nothing.
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(parent)
    replayed = await stack.submit("@0", "agent", _PROMPT)
    assert (replayed.cached, replayed.result) == (True, "done")
    resumed = run_usage(stack.store, parent)
    assert (resumed["cost_usd"], resumed["attempt_cost_usd"]) == (pytest.approx(0.50), 0.0)
    # The run inside ended long ago for the retention pass, and its outer run lives: what it spent stays counted.
    assert stack.store.prune("9999-01-01T00:00:00Z") == 0
    assert run_usage(stack.store, parent)["cost_usd"] == pytest.approx(0.50)


@pytest.mark.asyncio
async def test_finished_parent_attempt_keeps_spend_after_nested_child_resumes_independently(
    stack: WorkflowStack,
) -> None:
    """The parent's retry owns the spend of the nested run it reopened, even after that child moves on."""
    parent = (await stack.start()).run_id
    launch = tool_args("workflow", "workflow_write", action="start", source=_SOURCE)
    stack.child_script(
        answer("first", usage(100_000, 0)),
        answer("reopened", usage(200_000, 0)),
        answer("independent", usage(300_000, 0)),
    )
    started = await stack.submit("@0", "tool", launch)
    child = (await _nested(stack, parent)).run_id
    stack.run_id = child
    assert await stack.result("@0", "agent", {"prompt": "First"}) == "first"
    await stack.engine.cancel(child, reason="Interrupted.", state=WorkflowRunState.INTERRUPTED)
    stack.run_id = parent
    assert (await stack.settled(started)).state == "cancelled"
    await stack.finish_attempt("First parent report")

    await stack.resume(parent)
    restarted = await stack.submit("@0", "tool", launch)
    reopened = await _nested(stack, parent)
    assert (reopened.run_id, reopened.attempt) == (child, 2)
    stack.run_id = child
    assert await stack.result("@1", "agent", {"prompt": "Reopened"}) == "reopened"
    await stack.finish_attempt("Reopened child report")
    stack.run_id = parent
    assert (await stack.settled(restarted)).state == "completed"
    await stack.finish_attempt("Final parent report")
    before = run_usage(stack.store, parent)
    assert (before["cost_usd"], before["attempt_cost_usd"]) == pytest.approx((0.30, 0.20))

    await stack.call("workflow_write", action="resume", run_id=child)
    await _nested(stack, parent)
    stack.run_id = child
    assert await stack.result("@2", "agent", {"prompt": "Independent"}) == "independent"
    await stack.finish_attempt("Independent child report")
    assert run_usage(stack.store, parent) == before


@pytest.mark.asyncio
async def test_schema_retry_counts_nested_workflow_spend_in_explicit_node_cap(stack: WorkflowStack) -> None:
    """A wrong final answer cannot buy a correction after its own and nested spend reach the node cap."""
    await stack.start()
    parent = stack.run_id
    model = stack.child_script(
        calls(_START, metrics=usage(20_000, 0)),
        answer("inside", usage(50_000, 0)),
        answer("wrong", usage(40_000, 0)),
        answer('{"would": "match"}'),
    )
    receipt = await stack.submit("@0", "agent", {**_PROMPT, "schema": {"type": "object"}, "max_cost_usd": 0.10})
    child = await _nested(stack, parent)
    stack.run_id = child.run_id
    assert await stack.result("@0", "agent", {"prompt": "Work inside"}) == "inside"
    await stack.finish_attempt(result="Nested work done")

    stack.run_id = parent
    settled = await stack.settled(receipt)
    assert settled.error is not None
    assert "cost-limited agent's final answer" in str(settled.error.get("message"))
    assert len(model.requests) == 3
    assert stack.store.usage_summary(parent).totals["cost_usd"] == pytest.approx(0.06)
    assert run_usage(stack.store, parent)["cost_usd"] == pytest.approx(0.11)


@pytest.mark.asyncio
async def test_resume_inside_outer_workflow_counts_nested_spend_once(stack: WorkflowStack) -> None:
    """New spend from the resumed run counts once, against both the workflow and its invoking node."""
    await stack.start(max_cost_usd=1.0)
    parent = stack.run_id
    model = stack.child_script(calls(_START, metrics=usage(50_000, 0)), answer("first", usage(300_000, 0)))
    receipt = await stack.submit("@0", "agent", {**_PROMPT, "max_cost_usd": 0.90})
    child = await _nested(stack, parent)
    caller_id = delegation_child(stack.node_job("@0")).delegation_id
    resume = tool_call("workflow_write", "c2", action="resume", run_id=child.run_id, rerun=["n1"])
    model.turns.extend(
        [
            calls(resume, metrics=usage(50_000, 0)),
            answer("second", usage(200_000, 0)),
            answer("done", usage(100_000, 0)),
        ],
    )
    stack.run_id = child.run_id
    assert await stack.result("@0", "agent", {"prompt": "Work"}) == "first"
    await stack.finish_attempt(result="initial report")
    await stack.until(lambda: stack.store.get_run(child.run_id).attempt == 2)
    binding = lookup_workflow_budget_binding(child.run_id)
    assert binding is not None
    assert binding.parent_child_id == caller_id
    assert binding.budget.remaining_for_child(caller_id) == pytest.approx(0.50)
    assert await stack.result("@0", "agent", {"prompt": "Work"}) == "second"
    assert binding.budget.remaining_for_child(caller_id) == pytest.approx(0.30)
    await stack.finish_attempt(result="resumed report")

    stack.run_id = parent
    assert (await stack.settled(receipt)).result == "done"
    assert "resumed report" in str(model.requests[-1].messages[-1].content)
    inner = run_usage(stack.store, child.run_id)
    assert (inner["cost_usd"], inner["attempt_cost_usd"]) == (pytest.approx(0.50), pytest.approx(0.20))
    assert run_usage(stack.store, parent)["cost_usd"] == pytest.approx(0.70)
    assert stack.store.usage_summary(parent).totals["cost_usd"] == pytest.approx(0.20)


@pytest.mark.asyncio
async def test_independent_resume_receives_only_new_spend_from_formerly_nested_run(stack: WorkflowStack) -> None:
    """A standalone caller of resume gets the new attempt's receipt, despite its original nesting in storage."""
    await stack.start()
    parent = stack.run_id
    stack.child_script(calls(_START), answer("inside", usage(300_000, 0)), answer("done"))
    receipt = await stack.submit("@0", "agent", _PROMPT)
    nested = await _nested(stack, parent)
    stack.run_id = nested.run_id
    assert await stack.result("@0", "agent", {"prompt": "Work"}, {"name": "work"}) == "inside"
    await stack.finish_attempt(result="nested")
    stack.run_id = parent
    assert (await stack.settled(receipt)).result == "done"
    await stack.finish_attempt(result="parent")

    stack.child_script(answer("new spend", usage(200_000, 0)))
    cost = SubagentCost()
    budget = RunCostBudget(1.0)
    budget.register_child("caller", None, None)
    async with asyncio.TaskGroup() as group:
        with receiving_subagent_cost(cost), run_cost_budget_scope(budget):
            report = group.create_task(
                stack.call(
                    "workflow_write",
                    depth=1,
                    action="resume",
                    run_id=nested.run_id,
                    call_id="resume",
                    rerun=["n1"],
                ),
            )
        await stack.until(lambda: report.done() or stack.store.get_run(nested.run_id).attempt == 2)
        stack.run_id = nested.run_id
        assert await stack.result("@0", "agent", {"prompt": "Work"}, {"name": "work"}) == "new spend"
        await stack.finish_attempt(result="resumed")

    assert "resumed" in report.result()
    run = stack.store.get_run(nested.run_id)
    assert (run.parent_run_id, run.state, run.result) == (parent, WorkflowRunState.COMPLETED, "resumed")
    assert cost.receipts == {run.budget_scope_key: pytest.approx(0.20)}
    assert cost.workflows_usd == pytest.approx(0.20)
    assert budget.child_spend_usd == pytest.approx(0.20)
    budget.restore_child_receipts("caller", cost.receipts, unknown=cost.unknown)
    assert budget.child_spend_usd == pytest.approx(0.20)
    assert run_usage(stack.store, run.run_id)["cost_usd"] == pytest.approx(0.50)

    set_run(stack.store, run.run_id, owner="later-invocation", state=WorkflowRunState.STARTING)
    stack.store.add_usage(run.run_id, "@0", 3, 1, 3, {"cost_usd": 0.125})
    replay = SubagentCost()
    with receiving_subagent_cost(replay):
        original = await stack.call("workflow_write", depth=1, action="resume", run_id=run.run_id, call_id="resume")
    assert "resumed" in original
    assert replay.workflows_usd == pytest.approx(0.20)


@pytest.mark.asyncio
@pytest.mark.parametrize("unknown", [False, True])
async def test_workflow_attempt_without_known_spend_records_only_unknown_cost(
    stack: WorkflowStack,
    unknown: bool,
) -> None:
    """Zero known spend isn't a receipt; an unpriced attempt still leaves evidence of incomplete cost."""
    await stack.start()
    run = stack.store.get_run(stack.run_id)
    if unknown:
        stack.store.add_usage(run.run_id, "@0", 1, 1, run.attempt, {"cost_unknown": True}, epoch=run.epoch)
    await stack.finish_attempt(result="done")
    run = stack.store.get_run(run.run_id)
    cost = SubagentCost()
    with receiving_subagent_cost(cost):
        await receive_workflow_attempt_cost(stack.store, run, nested=False)
    assert cost.usd is None
    assert cost.unknown is unknown
    assert cost.received == ({run.budget_scope_key} if unknown else set())


@pytest.mark.asyncio
async def test_agent_that_a_restart_continued_is_charged_for_the_turn_it_cut_short_too(stack: WorkflowStack) -> None:
    """The turn before the restart spent ten cents and the one after it twenty: the run's total holds both.

    So it does the thirty cents of the subagent that the first turn ran. What was spent before the restart is no
    cost of the attempt that followed it.
    """
    await stack.start()
    working = asyncio.Event()

    async def held() -> None:
        working.set()
        await asyncio.Event().wait()

    helped = calls(tool_call("run_subagent", "c1", task="Help.", agent_name="helper"), metrics=usage(100_000, 0))
    stack.child_script(helped, [Await(held), *answer("never")])
    stack.child_script(answer("helped", usage(300_000, 0)), agent="helper")
    await stack.submit("@0", "agent", _PROMPT)
    await asyncio.wait_for(working.wait(), 5)
    await stack.restart()
    assert await stack.recover() == [stack.run_id]
    stack.child_script(answer("continued", usage(200_000, 0)))

    await stack.continue_agents()

    assert await stack.result("@0", "agent", _PROMPT) == "continued"
    used = run_usage(stack.store, stack.run_id)
    assert (used["input_tokens"], used["cost_unknown"]) == (300_000, False)
    assert (used["cost_usd"], used["attempt_cost_usd"]) == (pytest.approx(0.60), pytest.approx(0.20))


@pytest.mark.asyncio
async def test_cut_short_turn_on_an_unpriced_model_with_a_priced_subagent_leaves_a_lower_bound(
    stack: WorkflowStack,
) -> None:
    """What the turn before the restart spent itself has no price, and what its subagent cost has: both are kept.

    The total holds the subagent's thirty cents and the continued turn's twenty, and says that it is no exact amount.
    The reproducer of the second full review (Astra M3).
    """
    await stack.start()
    working = asyncio.Event()

    async def held() -> None:
        working.set()
        await asyncio.Event().wait()

    helped = calls(tool_call("run_subagent", "c1", task="Help.", agent_name="helper"), metrics=usage(1_000, 0))
    # A model the operator's configuration has no price for, until the restart.
    stack.models["watcher"] = ScriptedModel([helped, [Await(held), *answer("never")]])
    stack.child_script(answer("helped", usage(300_000, 0)), agent="helper")
    await stack.submit("@0", "agent", _PROMPT)
    await asyncio.wait_for(working.wait(), 5)
    await stack.restart()
    assert await stack.recover() == [stack.run_id]
    stack.child_script(answer("continued", usage(200_000, 0)))

    await stack.continue_agents()

    assert await stack.result("@0", "agent", _PROMPT) == "continued"
    used = run_usage(stack.store, stack.run_id)
    assert (used["cost_usd"], used["attempt_cost_usd"], used["cost_unknown"]) == (
        pytest.approx(0.50),
        pytest.approx(0.20),
        True,
    )


@pytest.mark.asyncio
async def test_repeated_call_of_the_same_agent_finds_the_same_nested_run(stack: WorkflowStack) -> None:
    """The nested run is found by what started it and not by a call's ID: a repeated call starts no second run.

    An agent that a restart cut short repeats its call under a new ID. It waits for the run while that still runs,
    and gets the stored report once it has ended.
    """
    await stack.start()
    parent = stack.run_id
    gate = asyncio.Event()
    again = tool_call("workflow_write", "c2", action="start", source=_SOURCE, args={"n": 1})
    model = stack.child_script(calls(_START), calls(again), [Await(gate.wait), *answer("done")])
    receipt = await stack.submit("@0", "agent", _PROMPT)
    child = await _nested(stack, parent)

    await _report(stack, child.run_id, "the nested report")
    await stack.until(lambda: len(model.requests) == 3)

    assert [run.run_id for run in stack.store.child_runs(parent)] == [child.run_id]
    assert "the nested report" in str(model.requests[2].messages[-1].content)
    gate.set()
    assert (await stack.settled(receipt)).result == "done"


@pytest.mark.asyncio
async def test_other_arguments_and_a_rerun_of_the_call_start_runs_of_their_own(stack: WorkflowStack) -> None:
    """The nested run's key holds the arguments and the generation of the call: either one changed is another run."""
    await stack.start()
    parent = stack.run_id
    other = tool_call("workflow_write", "c2", action="start", source=_SOURCE, args={"n": 2})
    stack.child_script(calls(_START), calls(other), answer("done"), calls(_START), answer("again"))

    async def report_the_next(total: int) -> None:
        running = WorkflowRunState.RUNNING
        await stack.until(
            lambda: (
                [len(runs := stack.store.child_runs(parent)), [run.state for run in runs].count(running)] == [total, 1]
            ),
        )
        [child] = [run for run in stack.store.child_runs(parent) if run.state is running]
        await _report(stack, child.run_id, f"report {total}")

    receipt = await stack.submit("@0", "agent", _PROMPT)
    await report_the_next(1)
    await report_the_next(2)
    assert (await stack.settled(receipt)).result == "done"
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(parent, rerun=["n1"])
    receipt = await stack.submit("@0", "agent", _PROMPT)
    await report_the_next(3)

    assert (await stack.settled(receipt)).result == "again"
    assert len({run.origin_job_id for run in stack.store.child_runs(parent)}) == 3


def _delegate(**arguments: object) -> dict[str, object]:
    return tool_args("delegate", "run_subagent", task="Help with this.", **arguments)


def _agent_jobs(stack: WorkflowStack) -> int:
    return len([job for job in stack.jobs.retained_jobs() if job.kind == "delegation"])


@pytest.mark.asyncio
async def test_script_tool_delegate_becomes_an_agent_node_with_a_job(stack: WorkflowStack) -> None:
    """A script's `tool("delegate", "run_subagent", ...)` runs as `agent()` does: an agent node, with a job of its own."""
    await stack.start()
    model = stack.child_script(answer("helped"))

    assert await stack.result("@0", "tool", _delegate(system_prompt="You help.")) == "helped"

    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert (node.kind, node.state, node.request["prompt"], node.request["system"]) == (
        "agent",
        _COMPLETED,
        "Help with this.",
        "You help.",
    )
    assert node.handle is not None
    assert (node.handle.kind, stack.node_job("@0").kind, len(model.requests)) == ("job", "delegation", 1)
    # The same call of a resumed script is the saved answer: no agent runs again.
    assert (await stack.submit("@0", "tool", _delegate(system_prompt="You help."))).result == "helped"
    assert (stack.counting_tool.calls, _agent_jobs(stack)) == (0, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_denied_or_approval_required_script_tool_delegate_launches_nothing_until_approved(
    gated: WorkflowStack,
    approved: bool,
) -> None:
    """The operator's rule for `run_subagent` holds for a script's call of it: no agent starts before the decision.

    The call shows as waiting for an approval meanwhile, and a denial fails it with kind `denied`.
    """
    # With a place for one working call, which an earlier call used: the call that waited for its decision has none
    # before it starts.
    await gated.start(max_concurrent=1)
    assert await gated.result("@9", "tool", tool_args("counter", "text", size=1)) == "x"
    gated.resolver.hold_approvals = asyncio.Event()
    gated.resolver.decision = ToolApprovalDecision(approved=approved, reason=None if approved else "No.")
    gated.child_script(answer("helped"), agent="helper")

    receipt = await gated.submit("@0", "tool", _delegate(agent_name="helper"))
    await gated.until(lambda: gated.resolver.asks == ["delegate.run_subagent"])
    await gated.until(lambda: gated.store.get_run(gated.run_id).state is WorkflowRunState.WAITING)

    node = gated.store.get_node(gated.run_id, "@0")
    assert node is not None
    assert (node.kind, node.state, node.waiting_on, _agent_jobs(gated)) == (
        "agent",
        WorkflowNodeState.WAITING,
        "approval",
        0,
    )
    gated.resolver.hold_approvals.set()
    ended = await gated.settled(receipt)
    if approved:
        assert (ended.result, _agent_jobs(gated)) == ("helped", 1)
    else:
        assert (ended.state, (ended.error or {}).get("kind"), _agent_jobs(gated)) == ("failed", "denied", 0)
        assert gated.models["helper"].requests == []
    # The call that ended, denied or not, holds no place: the next call of a run with one place runs.
    assert await asyncio.wait_for(gated.result("@1", "tool", tool_args("counter", "text", size=2)), 5) == "xx"


@pytest.mark.asyncio
async def test_script_tool_start_workflow_passes_the_same_gate(gated: WorkflowStack) -> None:
    """A script's `tool("workflow", "workflow", action="start", ...)` asks as the rule says, and then runs a run inside its run."""
    await gated.start(depth=1)
    parent = gated.run_id
    gated.resolver.hold_approvals = asyncio.Event()

    receipt = await gated.submit("@0", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
    await gated.until(lambda: gated.resolver.asks == ["workflow.workflow_write"])
    assert gated.store.child_runs(parent) == []
    gated.resolver.hold_approvals.set()
    child = await _nested(gated, parent)

    # A script is no agent: the run it starts is as deep as its own.
    assert (child.parent_run_id, child.parent_node_key, child.depth) == (parent, "@0", 1)
    assert _group(gated, child).lane == "@0"
    await _report(gated, child.run_id, "the nested report")
    assert (await gated.settled(receipt)).result == "the nested report"
    assert _group(gated, child).state is _COMPLETED


@pytest.mark.asyncio
async def test_script_tool_continue_subagent_is_refused_with_what_to_use(stack: WorkflowStack) -> None:
    """A session of a subagent is not a script's to continue through `tool()`: the call says so and runs nothing."""
    await stack.start()

    with pytest.raises(NodeFailed, match="continue_subagent") as refused:
        await stack.result("@0", "tool", tool_args("delegate", "continue_subagent", subagent_id="s1", task="More."))

    assert (refused.value.kind, _agent_jobs(stack)) == ("refused", 0)


@pytest.mark.asyncio
async def test_depth_limit_refuses_the_fourth_level(stack: WorkflowStack) -> None:
    """The agents of a run are one level below the agent that started it: a run at the deepest level starts none."""
    await stack.start(depth=3)
    model = stack.child_script(answer("never"))

    with pytest.raises(NodeFailed, match="the maximum delegation depth was reached") as refused:
        await stack.result("@0", "agent", _PROMPT)

    assert (refused.value.kind, model.requests, _agent_jobs(stack)) == ("refused", [], 0)


@pytest.mark.asyncio
async def test_nested_run_of_an_agent_is_one_level_deeper_than_its_parent(stack: WorkflowStack) -> None:
    """Depth is the real chain of agents: the run an agent at depth two starts is at depth two, and its agents at three."""
    await stack.start(depth=1)
    stack.child_script(calls(_START), answer("done"))
    await stack.submit("@0", "agent", _PROMPT)

    child = await _nested(stack, stack.run_id)

    assert child.depth == 2


@pytest.mark.asyncio
async def test_workflow_agent_message_lands_in_the_originating_thread(stack: WorkflowStack) -> None:
    """A workflow agent's tools act in the room and the thread its run was started in, where `matrix_message` sends.

    `matrix_message` takes its target from the call's context (`resolve_context_thread_id`), so the context the
    agent's tool call runs in is what decides where its message lands.
    """
    await stack.start()
    run = stack.store.get_run(stack.run_id)
    seen: list[tuple[str, str | None, str | None]] = []

    def where() -> None:
        context = get_tool_runtime_context()
        assert context is not None
        thread = resolve_context_thread_id(context, room_id=context.room_id, thread_id=None)
        seen.append((context.room_id, thread, context.requester_id))

    stack.counting_tool.before_effect = where
    stack.child_script(calls(tool_call("append", "c1", line="a")), answer("done"))

    assert await stack.result("@0", "agent", _PROMPT) == "done"

    assert seen == [(run.room_id, run.thread_root_event_id, run.owner_user_id)]
    assert (run.room_id, run.thread_root_event_id) == ("!room:example.test", "$thread:example.test")


@pytest.mark.asyncio
async def test_restart_during_a_scripts_nested_run_ends_its_call_indeterminate(stack: WorkflowStack) -> None:
    """A script's `workflow(action="start", ...)` call that a restart cut short may have done anything: it is not made again.

    The run it started goes on by itself, as the one run it is.
    """
    await stack.start()
    parent = stack.run_id
    start = tool_args("workflow", "workflow_write", action="start", source=_SOURCE)
    await stack.submit("@0", "tool", start)
    child = await _nested(stack, parent)

    await stack.restart()
    assert set(await stack.recover()) == {parent, child.run_id}

    stack.run_id = parent
    with pytest.raises(NodeFailed) as cut_short:
        await stack.result("@0", "tool", start)
    assert cut_short.value.kind == "indeterminate"
    inside = [(run.run_id, run.state) for run in stack.store.child_runs(parent)]
    assert inside == [(child.run_id, WorkflowRunState.RUNNING)]


async def _retire_attempts(stack: WorkflowStack, *runs: WorkflowRun, reason: str) -> None:
    """Revoke the selected live attempts, then confirm their processes have stopped."""
    assert stack.context.orchestrator is not None
    assert stack.context.orchestrator.running
    assert not stack.engine.closed
    attempts = []
    for run in runs:
        assert run.script_run_id is not None
        attempts.append(run.script_run_id)
        await stack.scripts.revoke(run.script_run_id, reason=reason)
    for attempt in attempts:
        await stack.scripts.reconcile_durable(run_id=attempt)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "reason", "child_state"),
    [
        pytest.param("start", PLUGIN_TOOLS_CHANGED, WorkflowRunState.RUNNING, id="start-plugin-reload"),
        pytest.param("resume", PLUGIN_TOOLS_CHANGED, WorkflowRunState.RUNNING, id="resume-plugin-reload"),
        pytest.param("start", MAX_RUNTIME_EXCEEDED, WorkflowRunState.STARTING, id="timeout-while-starting"),
        pytest.param("start", OWNER_AGENT_REMOVED, WorkflowRunState.RUNNING, id="start-owner-removed"),
        pytest.param("resume", OWNER_AGENT_REMOVED, WorkflowRunState.RUNNING, id="resume-owner-removed"),
    ],
)
async def test_attempt_revocation_of_a_script_waiting_inline(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    reason: str,
    child_state: WorkflowRunState,
) -> None:
    """Ending only an attempt hands its inline work to recovery; permanent revocation still stops it."""
    target = None
    if action == "resume":
        target = await stack.start(_SOURCE)
        await stack.finish_attempt("First report")
    parent = await stack.start(_SOURCE)
    with monkeypatch.context() as patch:
        if child_state is WorkflowRunState.STARTING:
            # Keep the first launch waiting for its owner's access, without affecting the parent's tool call.
            access = stack.engine.owner_access
            patch.setattr(stack.engine, "owner_access", lambda run: "pending" if run.parent_run_id else access(run))
        if target is None:
            await stack.submit("@0", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
            child = await _nested(stack, parent.run_id, child_state)
        else:
            resume = tool_args("workflow", "workflow_write", action="resume", run_id=target.run_id)
            await stack.submit("@0", "tool", resume)
            await stack.until(lambda: stack.store.get_run(target.run_id).state is child_state)
            child = stack.store.get_run(target.run_id)
        assert stack.engine.attended(child.owner)
        runs = (child, parent) if reason == PLUGIN_TOOLS_CHANGED else (parent,)
        await _retire_attempts(stack, *runs, reason=reason)

    assert not stack.engine.attended(child.owner)
    preserved = stack.store.get_run(child.run_id).state
    if reason == OWNER_AGENT_REMOVED:
        assert preserved is WorkflowRunState.CANCELLED
    else:
        recovered = await stack.maintain()
        assert (preserved, set(recovered)) == (child_state, {parent.run_id, child.run_id})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("job_id", "parent_state", "already_cancelled"),
    [
        pytest.param(None, WorkflowRunState.INTERRUPTED, False, id="idle-resume-limit"),
        pytest.param("job:parent", WorkflowRunState.CANCELLED, False, id="stopped-job"),
        pytest.param("job:parent", WorkflowRunState.CANCELLED, True, id="already-cancelled-stopped-job"),
    ],
)
async def test_recovery_does_not_restart_the_inline_child_of_an_ending_parent(
    stack: WorkflowStack,
    job_id: str | None,
    parent_state: WorkflowRunState,
    already_cancelled: bool,
) -> None:
    """A reload must stop the child when its parent cannot resume, even if the parent already ended."""
    parent = await stack.start(_SOURCE, owner=job_id, job_id=job_id)
    await stack.submit("@0", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
    child = await _nested(stack, parent.run_id)
    if job_id is None:
        parent = set_run(stack.store, parent.run_id, idle_resumes=engine_module._MAX_IDLE_RESUMES)
    await _retire_attempts(stack, child, parent, reason=PLUGIN_TOOLS_CHANGED)
    # Reconcile the interrupted processes into runs waiting for their next attempts.
    for run in (child, parent):
        assert (await stack.engine.settle(run, replay=True)).state is WorkflowRunState.STARTING
    if already_cancelled:
        set_run(stack.store, parent.run_id, state=WorkflowRunState.CANCELLED)
        assert all(run.run_id != parent.run_id for run in stack.store.list_runs(include_finished=False))
    launched = list(stack.scripts.launched)

    recovered = await recover_runs(
        stack.engine,
        lambda job: "stopped" if job == job_id else "ended",
        lambda _job: asyncio.Lock(),
    )

    saved_child = stack.store.get_run(child.run_id)
    assert saved_child.attempt == 1
    assert saved_child.state is WorkflowRunState.CANCELLED
    saved_parent = stack.store.get_run(parent.run_id)
    assert saved_parent.state is parent_state
    if job_id is None:
        assert saved_parent.error is not None
        assert saved_parent.error.startswith("Stopped resuming after ")
    assert recovered == []
    assert stack.scripts.launched == launched


@pytest.mark.asyncio
async def test_held_agent_of_script_resumed_root_respects_its_stopped_owner(stack: WorkflowStack) -> None:
    """A nested-caller owner fences continuation even when the agent's run has no historical parent."""
    target = await stack.start(_SOURCE)
    await stack.finish_attempt(result="original report")
    stack.continues = lambda job: job.kind in ("workflow", "delegation")
    handle = json.loads(await stack.call("workflow_write", action="start", source=_SOURCE))
    stack.run_id = handle["run_id"]
    await stack.until(lambda: stack.store.get_run(handle["run_id"]).state is WorkflowRunState.RUNNING)
    resume = tool_args("workflow", "workflow_write", action="resume", run_id=target.run_id)
    await stack.submit("@0", "tool", resume)
    await stack.until(lambda: stack.store.get_run(target.run_id).attempt == 2)
    stack.run_id = target.run_id
    model = stack.child_script(calls(tool_call("text", "checkpoint", size=1)), [Await(asyncio.Event().wait)])
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: len(model.requests) == 2)

    await stack.kill()
    await stack.jobs.cancel(handle["job_id"], owner=stack.context.execution_identity, depth=0)
    await wait_for_status(stack.jobs, handle["job_id"], "cancelled")
    resumed = stack.store.get_run(target.run_id)
    assert resumed.parent_run_id is None
    assert resumed.owner is not None
    assert resumed.owner.startswith(f"nested-caller:{handle['run_id']}:")
    assert resumed.state is WorkflowRunState.RUNNING
    assert any(job.kind == "delegation" for job in stack.jobs.awaiting_continuation())

    forbidden = stack.child_script(answer("must not resume"))
    await stack.continue_agents()
    assert stack.node_job("@0").status == "interrupted"
    assert not forbidden.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("at_idle_limit", [True, False], ids=["idle-resume-limit", "eligible"])
async def test_recovery_waits_for_a_held_parent_job_to_resume(stack: WorkflowStack, at_idle_limit: bool) -> None:
    """A held job must pass its own replay admission before recovery can restart its child."""
    job_id = "job:parent"
    parent = await stack.start(_SOURCE, owner=job_id, job_id=job_id)
    await stack.submit("@0", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
    child = await _nested(stack, parent.run_id)
    if at_idle_limit:
        parent = set_run(stack.store, parent.run_id, idle_resumes=engine_module._MAX_IDLE_RESUMES)
    await _retire_attempts(stack, child, parent, reason=PLUGIN_TOOLS_CHANGED)

    def job_standing(job: str) -> str:
        return "held" if job == job_id else "ended"

    recovered = await recover_runs(stack.engine, job_standing, lambda _job: asyncio.Lock())

    for run in (parent, child):
        saved = stack.store.get_run(run.run_id)
        assert (saved.state, saved.attempt) == (WorkflowRunState.STARTING, 1)
    assert recovered == []

    resumed = await stack.engine.launch(parent.run_id)
    if at_idle_limit:
        assert (resumed.state, resumed.attempt) == (WorkflowRunState.INTERRUPTED, 1)
        expected = (WorkflowRunState.CANCELLED, 1)
    else:
        assert (resumed.state, resumed.attempt) == (WorkflowRunState.RUNNING, 2)
        assert await recover_runs(stack.engine, job_standing, lambda _job: asyncio.Lock()) == [child.run_id]
        expected = (WorkflowRunState.RUNNING, 2)
    saved_child = stack.store.get_run(child.run_id)
    assert (saved_child.state, saved_child.attempt) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("launch_order", ["recovery-launch", "before-revocation", "after-revocation"])
async def test_recovery_waits_for_reload_before_starting_a_nested_run(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    launch_order: str,
) -> None:
    """A child handed off before its first attempt can start once reload reopens launch admission."""
    parent = await stack.start(_SOURCE)
    launch_entered: asyncio.Future[asyncio.Task[WorkflowRun]] = asyncio.get_running_loop().create_future()
    release_launch = asyncio.Event()
    ensure_budget = stack.engine.ensure_run_budget

    async def pause_child_launch(run: WorkflowRun) -> dict[str, object]:
        if run.parent_run_id is not None and not launch_entered.done():
            task = asyncio.current_task()
            assert task is not None
            launch_entered.set_result(task)
            await release_launch.wait()
        return await ensure_budget(run)

    in_flight = launch_order != "recovery-launch"
    with monkeypatch.context() as patch:
        if in_flight:
            patch.setattr(stack.engine, "ensure_run_budget", pause_child_launch)
        else:
            access = stack.engine.owner_access
            patch.setattr(stack.engine, "owner_access", lambda run: "pending" if run.parent_run_id else access(run))
        await stack.submit("@0", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
        child = await _nested(stack, parent.run_id, WorkflowRunState.STARTING)
        launch = await launch_entered if in_flight else None
        # The script manager fences launches until the reload publishes its config.
        stack.scripts.refuse_launch = ScriptRuntimeNotReadyError(
            "Background script runtime reconciliation is in progress.",
        )
        if launch is not None and launch_order == "before-revocation":
            release_launch.set()
            waiting = await launch
            assert (waiting.state, waiting.attempt, waiting.error) == (WorkflowRunState.STARTING, 0, None)
            assert stack.engine.attended(child.owner)
        await _retire_attempts(stack, parent, reason=PLUGIN_TOOLS_CHANGED)
        assert not stack.engine.attended(child.owner)
        if launch is not None and launch_order == "after-revocation":
            release_launch.set()
            await launch

    assert await stack.maintain() == []
    waiting = stack.store.get_run(child.run_id)
    assert (waiting.state, waiting.attempt, waiting.error) == (WorkflowRunState.STARTING, 0, None)

    stack.scripts.refuse_launch = None
    assert await stack.maintain() == [parent.run_id, child.run_id]
    started = stack.store.get_run(child.run_id)
    assert (started.state, started.attempt) == (WorkflowRunState.RUNNING, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("history", ["nested", "standalone", "taken-again"])
async def test_stopping_a_recovered_parent_follows_the_current_resume_owner(stack: WorkflowStack, history: str) -> None:
    """The parent stops the resume it owns, not a later independent resume of its former child."""
    if history == "standalone":
        child = await stack.start(_SOURCE)
        await stack.finish_attempt("Original report")
        parent = await stack.start(_SOURCE)
    else:
        parent = await stack.start(_SOURCE)
        start = tool_args("workflow", "workflow_write", action="start", source=_SOURCE)
        call = await stack.submit("@0", "tool", start)
        child = await _nested(stack, parent.run_id)
        await _report(stack, child.run_id, "Original report")
        assert (await stack.settled(call)).state == "completed"
        assert _group(stack, child).state is _COMPLETED

    resume = tool_args("workflow", "workflow_write", action="resume", run_id=child.run_id)
    await stack.submit("@1", "tool", resume)
    await stack.until(lambda: stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING)
    resumed = stack.store.get_run(child.run_id)
    assert resumed.attempt == 2
    assert stack.engine.attended(resumed.owner)
    await _retire_attempts(stack, resumed, parent, reason=PLUGIN_TOOLS_CHANGED)
    assert await stack.maintain() == [parent.run_id, child.run_id]
    assert not stack.engine.attended(resumed.owner)

    if history == "standalone":
        # The resumed script cannot stop its current parent and wait for itself to end.
        stack.run_id = child.run_id
        cancel = tool_args("workflow", "workflow_write", action="cancel", run_id=parent.run_id)
        with pytest.raises(NodeFailed, match="A call of a run cannot cancel"):
            await stack.result("@0", "tool", cancel)

    if history == "taken-again":
        await _report(stack, child.run_id, "Recovered report")
        await stack.call("workflow_write", action="resume", run_id=child.run_id)
        await stack.until(lambda: stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING)

    assert (await stack.engine.cancel(parent.run_id, reason="Stopped.")).state is WorkflowRunState.CANCELLED
    assert await stack.maintain() == []
    expected = WorkflowRunState.RUNNING if history == "taken-again" else WorkflowRunState.CANCELLED
    assert stack.store.get_run(child.run_id).state is expected


@pytest.mark.asyncio
async def test_stale_group_does_not_stop_a_child_resumed_independently(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the group missed its child's terminal write, it still does not own the child's next attempt."""
    parent = await stack.start(_SOURCE)
    start = tool_args("workflow", "workflow_write", action="start", source=_SOURCE)
    call = await stack.submit("@0", "tool", start)
    child = await _nested(stack, parent.run_id)
    with monkeypatch.context() as patch:
        patch.setattr(stack.engine, "_settle_group", AsyncMock())
        await _report(stack, child.run_id, "Original report")
    assert (await stack.settled(call)).state == "completed"
    assert _group(stack, child).state is _RUNNING

    await stack.call("workflow_write", action="resume", run_id=child.run_id)
    await stack.until(lambda: stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING)
    assert (await stack.engine.cancel(parent.run_id, reason="Stopped.")).state is WorkflowRunState.CANCELLED

    assert stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING
    assert _group(stack, child).state is _CANCELLED


@pytest.mark.asyncio
@pytest.mark.parametrize("bot_replaced", [False, True], ids=["reply-attended", "reply-open"])
async def test_plugin_reload_of_a_reply_whose_script_waits_inline(stack: WorkflowStack, bot_replaced: bool) -> None:
    """An attended reply's child restarts; an open reply left to replay keeps both runs pending."""
    owner = "turn:reply:delivery"
    root = stack.reserve(_SOURCE, owner=owner)

    async def reserve() -> WorkflowRun:
        return root

    async def reply_open(entity: str, reply_id: str, delivery_id: str) -> bool:
        assert (entity, reply_id, delivery_id) == (root.agent_name, "reply", "delivery")
        return True

    reply = asyncio.create_task(stack.engine.attend(owner, reserve, stack.context))
    try:
        await stack.until(lambda: stack.store.get_run(root.run_id).state is WorkflowRunState.RUNNING)
        parent = stack.store.get_run(root.run_id)
        await stack.submit("@0", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
        child = await _nested(stack, parent.run_id)
        await _retire_attempts(stack, child, parent, reason=PLUGIN_TOOLS_CHANGED)
        if bot_replaced:
            request_task_cancel(reply, process_shutdown=True)
            with pytest.raises(asyncio.CancelledError):
                await reply
        recovered = await stack.maintain(reply_open=reply_open)
        if bot_replaced:
            nested = stack.store.get_run(child.run_id)
            assert (recovered, nested.state, nested.attempt) == ([], WorkflowRunState.STARTING, 1)
            assert stack.store.get_run(parent.run_id).state is WorkflowRunState.STARTING
        else:
            await stack.until(lambda: stack.store.get_run(parent.run_id).attempt == 2)
            if not recovered:
                recovered = await stack.maintain(reply_open=reply_open)
            nested = stack.store.get_run(child.run_id)
            assert recovered == [child.run_id]
            assert (nested.state, nested.attempt) == (WorkflowRunState.RUNNING, 2)
    finally:
        if not reply.done():
            request_task_cancel(reply, process_shutdown=True)
        with suppress(asyncio.CancelledError):
            await reply


@pytest.mark.asyncio
async def test_broker_detach_of_a_script_waiting_inline(stack: WorkflowStack) -> None:
    """Detaching the broker before the engine closes leaves the nested run for recovery."""
    parent = await stack.start(_SOURCE)
    await stack.submit("@0", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
    child = await _nested(stack, parent.run_id)
    attempt = stack.attempt.run_id

    await stack.broker.detach_runs({attempt}, timeout_seconds=0)
    assert await drain_script_tool_cleanup(stack.broker, timeout_seconds=SETTLE_TIMEOUT_SECONDS)

    assert not stack.engine.attended(child.owner)
    assert stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
async def test_a_run_started_by_the_script_of_a_narrowed_run_has_no_more_tools_than_that_run(
    stack: WorkflowStack,
) -> None:
    """The broker's context has no persona, so the run inside takes the one its outer run was saved with."""
    persona = SubagentPersona("inline", "counter", "Count.", tools=("workflow", "counter.text"))
    await stack.start(persona=asdict(persona))
    parent = stack.run_id
    with pytest.raises(NodeFailed, match="not a tool of the agent"):
        await stack.result("@0", "tool", tool_args("counter", "append", line="outer"))

    await stack.submit("@1", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
    child = await _nested(stack, parent)
    stack.run_id = child.run_id

    assert child.persona is not None
    assert child.persona["tools"] == ["workflow", "counter.text"]
    with pytest.raises(NodeFailed, match="not a tool of the agent"):
        await stack.result("@0", "tool", tool_args("counter", "append", line="widened"))
    assert stack.counting_tool.lines == []


@pytest.mark.asyncio
async def test_a_resume_made_by_the_script_of_a_narrowed_run_narrows_the_run_it_takes(stack: WorkflowStack) -> None:
    """The broker's context has no persona: the resumed run gets what the run the resume is made in keeps.

    The reproducer of the second full review (Sol R2-A, Astra B2).
    """
    full = await stack.start()
    await stack.finish_attempt(result="first")
    persona = SubagentPersona("inline", "counter", "Count.", tools=("workflow", "counter.text"))
    limited = await stack.start(persona=asdict(persona))

    resume = tool_args("workflow", "workflow_write", action="resume", run_id=full.run_id, source=_SOURCE)
    await stack.submit("@0", "tool", resume)
    await stack.until(lambda: stack.store.get_run(full.run_id).state is WorkflowRunState.RUNNING)

    assert (full.persona, stack.store.get_run(full.run_id).persona) == (None, limited.persona)
    stack.run_id = full.run_id
    with pytest.raises(NodeFailed, match="not a tool of the agent"):
        await stack.result("@0", "tool", tool_args("counter", "append", line="widened"))
    assert stack.counting_tool.lines == []
    await stack.engine.cancel(limited.run_id, reason="Done.")


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["delegate", "append"])
async def test_every_tool_call_of_a_run_passes_the_one_check_before_it_is_saved_or_sent(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
) -> None:
    """A tool's call and an agent's behind a gate take the same step: the run's ceiling, then its owner's access now.

    The delegated call is the reproducer of the second full review (Sol B1): its gate was asked without the ceiling.
    """
    persona = SubagentPersona("inline", "counter", "Count.", tools=("workflow", "counter.text"))
    await stack.start(persona=asdict(persona))
    request = _delegate(system_prompt="You help.") if call == "delegate" else tool_args("counter", "append", line="a")
    asked: list[object] = []
    gate = ScriptToolBroker.execute_for_workflow
    monkeypatch.setattr(ScriptToolBroker, "execute_for_workflow", lambda *a, **kw: asked.append(a) or gate(*a, **kw))

    with pytest.raises(NodeFailed, match="is not a tool of the agent that started this run") as refused:
        await stack.result("@0", "tool", request)
    assert (refused.value.kind, asked, _agent_jobs(stack), stack.counting_tool.calls) == ("failed", [], 0, 0)

    # Inside the ceiling the owner's live access still decides, and a call waits while nobody can answer for it.
    inside = tool_args("counter", "text", size=1)
    monkeypatch.setattr(stack.engine, "owner_access", lambda _run: "pending")
    with pytest.raises(ScriptRuntimeUnavailableError):
        await stack.submit("@1", "tool", inside)
    monkeypatch.setattr(stack.engine, "owner_access", lambda _run: "revoked")
    with pytest.raises(NodeFailed, match="no longer has access") as revoked:
        await stack.result("@1", "tool", inside)
    assert (revoked.value.kind, asked, stack.counting_tool.calls) == ("failed", [], 0)


@pytest.mark.asyncio
async def test_script_tool_delegate_above_the_rate_limit_waits_and_then_runs(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate of a delegated call is a tool call of the script: above the calls per minute it waits, as they do."""
    monkeypatch.setattr(nodes_module, "_RATE_WAIT_SECONDS", 0.02)
    stack.limits = WorkflowLimits(max_tool_calls_per_minute=1)
    await stack.start()
    assert await stack.result("@0", "tool", tool_args("counter", "text", size=1)) == "x"
    model = stack.child_script(answer("helped"))

    receipt = await stack.submit("@1", "tool", _delegate(system_prompt="You help."))
    await asyncio.sleep(0.1)
    assert (receipt.state, model.requests) == ("queued", [])
    # A minute later, as the attempt's records tell it: the earlier call is old enough.
    with closing(sqlite3.connect(stack.script_store.database_path)) as records:
        records.execute("UPDATE script_calls SET created_at = '2000-01-01T00:00:00+00:00'")
        records.commit()

    assert (await stack.settled(receipt)).result == "helped"


@pytest.mark.asyncio
async def test_gate_that_answers_just_after_its_run_ended_queues_no_agent(gated: WorkflowStack) -> None:
    """A call the broker lets pass when its run has ended is not queued: the ended run keeps no place for it."""
    await gated.start()
    gated.resolver.hold_approvals = asyncio.Event()
    await gated.submit("@0", "tool", _delegate(agent_name="helper"))
    await gated.until(lambda: gated.resolver.asks == ["delegate.run_subagent"])
    run, node = gated.store.get_run(gated.run_id), gated.store.get_node(gated.run_id, "@0")
    await gated.engine.cancel(run.run_id, reason="Stopped.")
    assert node is not None
    assert gated.engine._runs.get(run.run_id) is None or gated.engine._runs[run.run_id].places is None

    async def passed() -> Any:  # noqa: ANN401
        return SimpleNamespace(state=ScriptCallState.COMPLETED, grant=None, result=None, metadata=None)

    await nodes_module.start_gated(gated.engine, run, node, passed)

    assert gated.engine._runs.get(run.run_id) is None or gated.engine._runs[run.run_id].places is None
    assert _agent_jobs(gated) == 0
