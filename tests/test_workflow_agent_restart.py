"""Tests for the agents of a workflow run across a restart of MindRoom, and for calls that wait for an approval.

Level: engine harness (`WorkflowStack`) with the real job runtime and real delegation; each agent's model is scripted.
A restart is the harness's `restart()`: the job runtime keeps the agents' jobs, and the coordinator's pass continues them.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest
import pytest_asyncio

from mindroom.approval import manager as approval_manager
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.delegation import continuation
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import bot_in_room
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
from mindroom.llm.messages import is_context_gauge_message
from mindroom.llm.usage import Decoded
from mindroom.orchestration import tool_job_runtime as job_coordinator_module
from mindroom.script_runs import manager as manager_module
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.launch_contract import WORKFLOW_INITIAL_CONTINUATION
from mindroom.script_runs.models import ScriptRunState
from mindroom.tool_jobs.runtime import JobAccessError
from mindroom.workers.backend_kinds import project_scratch_sandbox
from mindroom.workflow_runs import agent_nodes, amendments, peers
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs import nodes as nodes_module
from mindroom.workflow_runs.models import NodeProtection, NodeRequest, WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.replay import Prefix, is_direct_agent, node_digest, wire_digest
from mindroom.workflow_runs.store import WorkflowRunStoreError
from mindroom.workflow_runs.structured import schema_prompt
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.tool_job_helpers import JobApprovalCards, stopped_job_coordinator, wait_for_status
from tests.workflow_helpers import HeldWrite, NodeFailed, WorkflowStack, tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from mindroom.budgets.run_budget import RunCostBudget
    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.tool_jobs.runtime import BackgroundJob, BackgroundOutcome, _Entry
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun
    from mindroom.workflow_runs.store import WorkflowConnection, WorkflowRunStore

_PROMPT: dict[str, object] = {"prompt": "Do the long task"}
_APPEND = tool_args("counter", "append", line="a")


async def _opened(stack: WorkflowStack, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
    stack.continues = lambda job: job.kind == "delegation"
    await stack.open_jobs()
    stack.script_agents(monkeypatch)
    await stack.start()


@pytest_asyncio.fixture
async def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """The harness with the real job runtime, scripted agents and one started run; no tool asks for approval."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack:
        await _opened(stack, monkeypatch)
        yield stack
        await stack.close()


@pytest_asyncio.fixture
async def gated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """The same harness, whose operator asks for approval before `append` runs; `cards` holds the open cards."""
    with workflow_stack(tmp_path, extra_tools=("workflow",)) as stack:
        await _opened(stack, monkeypatch)
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), stack.jobs.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        stack.cards = cards  # type: ignore[attr-defined]
        yield stack
        if not cards.decision.done():
            cards.decision.cancel()
        await stack.close()


def _node(stack: WorkflowStack, key: str = "@0") -> WorkflowNode:
    node = stack.store.get_node(stack.run_id, key)
    assert node is not None
    return node


def _node_jobs(stack: WorkflowStack) -> list[BackgroundJob]:
    return [job for job in stack.jobs.retained_jobs() if job.kind == "delegation"]


def _sent(stack: WorkflowStack, request: int = -1) -> str:
    """Return what the owner's copy was sent as the user's message of one of its model requests."""
    messages = stack.models["watcher"].requests[request].messages
    return str([message.content for message in messages if message.role == "user"][-1])


async def _working(stack: WorkflowStack, *, after_append: bool, key: str = "@0") -> None:
    """Submit the agent call and leave its turn hanging in a model request, after one `append` or before any call."""
    hang = [Await(asyncio.Event().wait), *answer("never")]
    turns = [calls(tool_call("append", "c1", line="a"), metrics=usage(7, 2)), hang] if after_append else [hang]
    model = stack.child_script(*turns)
    await stack.submit(key, "agent", _PROMPT)
    await stack.until(lambda: len(model.requests) == len(turns))


async def _restarted(stack: WorkflowStack, *turns: object, continued: bool = True) -> None:
    """Restart the primary, script the agent's next turns, and run the starting primary's passes.

    With *continued* the coordinator continues the agents' jobs; without, its bot is no longer in the room, so each
    job ends as the restart left it.
    """
    await stack.restart()
    stack.child_script(*turns)
    await stack.continue_agents(joined=continued)
    assert await stack.recover() == [stack.run_id]


@pytest.mark.asyncio
async def test_running_agent_is_continued_not_restarted_and_its_node_attaches(stack: WorkflowStack) -> None:
    """A restart cuts the turn short; its job goes on as the same subagent, and the replayed call waits for it."""
    await _working(stack, after_append=True)
    before = stack.node_job("@0")

    await _restarted(stack, answer("done"))

    assert await stack.result("@0", "agent", _PROMPT) == "done"
    node, [job] = _node(stack), _node_jobs(stack)
    assert (node.generation, node.attempt, stack.counting_tool.lines) == (1, 2, ["a"])
    assert job.job_id == before.job_id
    child = delegation_child(job)
    assert (child.subagent_id, child.workflow_run_id, child.workflow_node_key, child.workflow_generation) == (
        delegation_child(before).subagent_id,
        stack.run_id,
        "@0",
        1,
    )
    assert "<interrupted_task>\nDo the long task\n</interrupted_task>" in _sent(stack)


@pytest.mark.asyncio
async def test_fresh_room_only_workflow_child_can_dispatch_from_cached_join(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh dispatch uses the normal room grant, not the stopped job's observation gate."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), other_agents=("roommate",)) as stack:
        room_id = stack.context.room_id
        stack.bot_rooms = {"roommate": (room_id,)}
        stack._open()
        stack.context.config.matrix_sync = MatrixSyncConfig(mode="sliding")
        await _opened(stack, monkeypatch)
        coordinator = stopped_job_coordinator(stack.jobs, stack.context.config, stack.context.runtime_paths, None)
        target = coordinator.bot_provider("roommate")
        assert target is not None
        assert target.client is not None
        target.client.rooms = {room_id: nio.MatrixRoom(room_id, "@roommate:test")}
        target.observed_sliding_join.return_value = False
        target.current_joined_room_ids = AsyncMock(return_value=None)
        coordinator.bot_provider = {"roommate": target}.get
        monkeypatch.setattr(stack.jobs, "_grant", coordinator._grant)

        model = stack.child_script(answer("done"), agent="roommate")
        assert await stack.result("@0", "agent", _PROMPT | {"agent": "roommate"}) == "done"
        assert len(model.requests) == 1
        target.current_joined_room_ids.assert_not_awaited()
        await stack.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("target_membership", ["joined late", "departed", "cached", "invited", "disabled"])
async def test_stopped_room_only_workflow_child_requires_its_targets_membership(  # noqa: PLR0915 - one workflow restart.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_membership: str,
) -> None:
    """The owner can deliver while the room-only target's membership is unknown, but cannot authorize it."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), other_agents=("roommate",)) as stack:
        room_id = stack.context.room_id
        stack.bot_rooms = {"roommate": (room_id,)}
        stack._open()
        await _opened(stack, monkeypatch)
        prompt = _PROMPT | {"agent": "roommate"}
        first = stack.child_script([Await(asyncio.Event().wait), *answer("never")], agent="roommate")
        await stack.submit("@0", "agent", prompt)
        await stack.until(lambda: len(first.requests) == 1)
        before = stack.node_job("@0")
        await stack.restart()
        model = stack.child_script(answer("done"), agent="roommate")
        config = stack.context.config
        config.matrix_sync = MatrixSyncConfig(mode="sliding")
        coordinator = stopped_job_coordinator(stack.jobs, config, stack.context.runtime_paths, stack.context)
        recipient = coordinator.bot_provider("watcher")
        target = stopped_job_coordinator(stack.jobs, config, stack.context.runtime_paths, None).bot_provider("roommate")
        assert recipient is not None
        assert recipient.client is not None
        assert target is not None
        assert target.client is not None
        recipient.client.rooms = {room_id: nio.MatrixRoom(room_id, "@watcher:test")}
        target.client.rooms = (
            {room_id: nio.MatrixRoom(room_id, "@roommate:test")} if target_membership == "cached" else {}
        )
        target.client.invited_rooms = (
            {room_id: nio.MatrixInvitedRoom(room_id, "@roommate:test")} if target_membership == "invited" else {}
        )
        target_roster = AsyncMock(return_value=frozenset({room_id}) if target_membership == "invited" else None)
        target.current_joined_room_ids = target_roster
        target.ensure_sliding_room_subscription = AsyncMock()
        target.is_room_retained = AsyncMock(return_value=True)
        recipient.has_initial_room_state = AsyncMock(return_value=True)
        recipient.is_room_retained = AsyncMock(return_value=True)
        target.observed_sliding_join.return_value = False
        coordinator.bot_provider = {"watcher": recipient, "roommate": target}.get
        if target_membership == "disabled":
            target.running = False
            coordinator.entity_unavailable = lambda name: name == "roommate"
        assert stack.context.orchestrator is not None
        stack.context.orchestrator.agent_bots["roommate"] = target
        monkeypatch.setattr(stack.jobs, "_grant", coordinator._grant)

        await stack.jobs.cancel_revoked()
        await coordinator._continue_stopped_jobs(stack.jobs)
        assert [job.job_id for job in stack.jobs.awaiting_continuation()] == [before.job_id]
        assert not model.requests

        if target_membership == "disabled":
            # The first pass starts the recipient's retention probe; the next can decide the job.
            try:
                await asyncio.gather(*coordinator._room_retention_probes.values())
                await coordinator._continue_stopped_jobs(stack.jobs)
                job = stack.jobs.retained_job(before.job_id)
                assert job is not None
                assert (job.status, model.requests) == ("interrupted", [])
            finally:
                await stack.close()
            return

        if target_membership in {"joined late", "invited"}:
            # Roster evidence can prompt observation, but cannot authorize a target that still looks invited or absent.
            await asyncio.gather(
                *coordinator._room_roster_probes.values(),
                *coordinator._room_retention_probes.values(),
            )
            await stack.jobs.cancel_revoked()
            await coordinator._continue_stopped_jobs(stack.jobs)
            assert [job.job_id for job in stack.jobs.awaiting_continuation()] == [before.job_id]
            assert not model.requests

        if target_membership == "joined late":
            # Keep the loop's timers real; only the reconciliation clock crosses the requester deadline.
            clock = SimpleNamespace(now=asyncio.get_running_loop().time())
            with monkeypatch.context() as patch:
                patch.setattr(
                    job_coordinator_module,
                    "asyncio",
                    SimpleNamespace(
                        create_task=asyncio.create_task,
                        timeout=asyncio.timeout,
                        get_running_loop=lambda: SimpleNamespace(time=lambda: clock.now),
                    ),
                )
                await coordinator._continue_stopped_jobs(stack.jobs)
                clock.now += 601
                await asyncio.gather(*coordinator._room_retention_probes.values())
                await coordinator._continue_stopped_jobs(stack.jobs)
                assert [job.job_id for job in stack.jobs.awaiting_continuation()] == [before.job_id]
                assert not model.requests
            target_roster.return_value = frozenset({room_id})
            await stack.jobs.cancel_revoked()
            await asyncio.gather(*coordinator._room_roster_probes.values())
            await stack.jobs.cancel_revoked()
            await asyncio.gather(*coordinator._room_retention_probes.values())
            target.ensure_sliding_room_subscription.assert_awaited_once_with(room_id)
            assert [job.job_id for job in stack.jobs.awaiting_continuation()] == [before.job_id]
            target.client.rooms[room_id] = nio.MatrixRoom(room_id, "@roommate:test")
            target.observed_sliding_join.return_value = True
        else:
            target_roster.return_value = frozenset()
        for _ in range(4):
            await asyncio.gather(
                *coordinator._room_roster_probes.values(),
                *coordinator._room_retention_probes.values(),
            )
            await stack.jobs.cancel_revoked()
            await coordinator._continue_stopped_jobs(stack.jobs)
        if target_membership == "joined late":
            await wait_for_status(stack.jobs, before.job_id, "completed")
            assert await stack.recover() == [stack.run_id]
            assert await stack.result("@0", "agent", prompt) == "done"
            assert stack.node_job("@0").job_id == before.job_id
            assert len(model.requests) == 1
        else:
            await wait_for_status(stack.jobs, before.job_id, "cancelled")
            assert not model.requests
        await stack.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("time_bound", [197.0, None], ids=["bounded", "unbounded"])
async def test_restarted_workflow_agent_keeps_only_remaining_work_time(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    time_bound: float | None,
) -> None:
    """A continuation uses the retained deadline, not a fresh timeout, and invents no unbounded limit."""
    clock = [1_000_000.0]
    monkeypatch.setattr(agent_nodes, "time", SimpleNamespace(time=lambda: clock[0]))
    meta = {} if time_bound is None else {"timeout": time_bound}
    first = stack.child_script([Await(asyncio.Event().wait), *answer("never")])
    await stack.submit("@0", "agent", _PROMPT, meta)
    await stack.until(lambda: len(first.requests) == 1)

    clock[0] += 107
    await _restarted(
        stack,
        *(calls(tool_call("read_peer_messages", f"peer-{i}"), metrics=usage(1000, 1)) for i in range(3)),
        answer("done"),
    )

    assert await stack.result("@0", "agent", _PROMPT, meta) == "done"
    assert delegation_child(stack.node_job("@0")).node_timeout_seconds == (90.0 if time_bound is not None else None)
    [meter] = [
        message.get_content_string()
        for message in stack.models["watcher"].requests[-1].messages
        if is_context_gauge_message(message) and not message.from_history
    ]
    if time_bound is None:
        assert " | node " not in meter
    else:
        assert "s/1.5m" in meter.partition(" | node ")[2]


@pytest.mark.asyncio
async def test_restart_before_the_first_tool_call_continues_with_the_full_prompt_at_the_same_depth(
    stack: WorkflowStack,
) -> None:
    """The child's task is only its node's label: the continuation is sent the whole prompt, which the run keeps."""
    prompt = "Summarize. " + "x" * 5_000
    stack.child_script([Await(asyncio.Event().wait), *answer("never")])
    await stack.submit("@0", "agent", {"prompt": prompt})
    await stack.until(lambda: len(stack.models["watcher"].requests) == 1)

    await _restarted(stack, answer("done"))

    assert await stack.result("@0", "agent", {"prompt": prompt}) == "done"
    job = stack.node_job("@0")
    child = delegation_child(job)
    assert (len(child.task), child.depth, _node(stack).generation) == (80, 1, 1)
    assert prompt in _sent(stack)
    # The run keeps the prompt; the job, whose every snapshot repeats its adapter, gets a mark for it and no copy.
    assert "x" * 100 not in json.dumps(job.adapter)


@pytest.mark.asyncio
async def test_restart_during_first_request_keeps_held_peer_mail(stack: WorkflowStack) -> None:
    """An unanswered first request must not acknowledge mail the restarted child still needs."""
    args, meta = {"prompt": "Review the draft", "name": "reviewer"}, {"name": "reviewer"}
    mail = "Review the appendix first"
    assert (await stack.result("@1", "send", {"to": "reviewer", "text": mail}))["held"]
    model = stack.child_script([Await(asyncio.Event().wait), *answer("never")])
    await stack.submit("@0", "agent", args, meta)
    await stack.until(lambda: len(model.requests) == 1)
    assert mail in _sent(stack)

    await _restarted(stack, calls(tool_call("read_peer_messages", "inbox")), answer("done"))

    assert await stack.result("@0", "agent", args, meta) == "done"
    assert mail in _sent(stack, 0)
    assert [
        json.loads(str(message.content))
        for message in stack.models["watcher"].requests[1].messages
        if message.role == "tool"
    ] == [{"messages": []}]


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor_committed", [False, True], ids=["before-cursor", "after-cursor"])
async def test_crash_after_accepting_peer_mail_keeps_the_answer_and_acknowledges_once(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cursor_committed: bool,
) -> None:
    """The exact same generation continues from its saved answer, with no duplicate automatic or explicit read."""
    loop = asyncio.get_running_loop()
    reached, release = asyncio.Event(), Event()
    commit = peers.ack_unread

    def stop_at_cursor(store: WorkflowRunStore, run_id: str, reader: peers.NodeRef, seqs: Sequence[int]) -> None:
        if cursor_committed:
            commit(store, run_id, reader, seqs)
        loop.call_soon_threadsafe(reached.set)
        assert release.wait(SETTLE_TIMEOUT_SECONDS)
        if not cursor_committed:
            commit(store, run_id, reader, seqs)

    monkeypatch.setattr(peers, "ack_unread", stop_at_cursor)
    args, meta = {"prompt": "Review the draft", "name": "reviewer"}, {"name": "reviewer"}
    mail, draft = "Review the appendix first", "I found the appendix."
    await stack.result("@1", "send", {"to": "reviewer", "text": mail})
    stack.child_script(answer(draft))
    await stack.submit("@0", "agent", args, meta)
    await asyncio.wait_for(reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    before = _node(stack)

    # kill() snapshots the databases before its first await, then lets the old tasks unwind.
    loop.call_soon(release.set)
    await stack.kill()
    reader = peers.NodeRef(before.key, before.generation, "reviewer")
    with peers.peek_unread(stack.store, stack.run_id, reader, ("reviewer", "*")) as unread:
        assert [entry["text"] for _, entry in unread] == ([] if cursor_committed else [mail])

    model = stack.child_script(calls(tool_call("read_peer_messages", "inbox")), answer("done"))
    await stack.continue_agents()
    assert await stack.recover() == [stack.run_id]
    assert await stack.result("@0", "agent", args, meta) == "done"
    assert _node(stack).generation == before.generation

    first, second = model.requests
    (received,) = [message for message in first.messages if message.meta.runtime_event == "workflow_peer"]
    assert received.from_history
    assert mail in received.get_content_string()
    assert any(message.from_history and message.content == draft for message in first.messages)
    assert [json.loads(str(message.content)) for message in second.messages if message.role == "tool"] == [
        {"messages": []},
    ]


@pytest.mark.asyncio
async def test_continuation_after_a_tool_call_is_sent_the_whole_prompt_however_long(stack: WorkflowStack) -> None:
    """What the call asks for may stand at the end of a long prompt: the continued agent is sent all of it."""
    prompt = "Append a line. " + "x" * 9_000 + " Then answer with the word tide."
    model = stack.child_script(
        calls(tool_call("append", "c1", line="a")),
        [Await(asyncio.Event().wait), *answer("never")],
    )
    await stack.submit("@0", "agent", {"prompt": prompt})
    await stack.until(lambda: len(model.requests) == 2)

    await _restarted(stack, calls(tool_call("append", "c2", line="b")), [Await(asyncio.Event().wait), *answer("never")])
    await stack.until(lambda: len(stack.models["watcher"].requests) == 2)

    assert f"<interrupted_task>\n{prompt}\n</interrupted_task>" in _sent(stack, 0)
    # The run keeps the prompt: the job, whose every snapshot repeats its adapter, keeps only what was put around it.
    assert "x" * 100 not in json.dumps(stack.node_job("@0").adapter)

    await _restarted(stack, answer("tide"))

    # A second restart puts the same prompt, whole, into what the agent is sent then.
    assert await stack.result("@0", "agent", {"prompt": prompt}) == "tide"
    assert (prompt in _sent(stack), stack.counting_tool.lines) == (True, ["a", "b"])


@pytest.mark.asyncio
async def test_continuation_usage_is_added_once(stack: WorkflowStack) -> None:
    """The node's usage is what the cut-short turn and its continuation used together, however often it is read."""
    await _working(stack, after_append=True)

    await _restarted(stack, answer("done", usage(5, 3)))

    assert await stack.result("@0", "agent", _PROMPT) == "done"
    await stack.until(lambda: stack.node_job("@0").consumed)
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)
    assert (await stack.submit("@0", "agent", _PROMPT)).cached
    totals = stack.store.usage_summary(stack.run_id).totals
    assert (totals["input_tokens"], totals["output_tokens"], totals["tool_calls"]) == (12, 5, 1)


@pytest.mark.asyncio
async def test_agent_that_cannot_be_continued_after_a_tool_call_is_indeterminate(stack: WorkflowStack) -> None:
    """A turn that had called a tool and cannot go on may have done anything: its call is not run again on its own."""
    await _working(stack, after_append=True)

    await _restarted(stack, continued=False)

    with pytest.raises(NodeFailed) as stopped:
        await stack.result("@0", "agent", _PROMPT)
    assert (stopped.value.kind, _node(stack).state) == ("indeterminate", WorkflowNodeState.INDETERMINATE)
    assert (stack.node_job("@0").status, stack.counting_tool.lines, len(_node_jobs(stack))) == ("interrupted", ["a"], 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("wrote", [False, True])
async def test_recovery_settles_a_pending_timeout_cancellation(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    wrote: bool,
) -> None:
    """Recovery reads the cause from the durable cancellation, without the waiter that asked for it."""
    await _working(stack, after_append=wrote)
    before = stack.node_job("@0")
    cleanup, release = stack.jobs._cleanup, asyncio.Event()

    async def held_cleanup(entry: _Entry) -> BackgroundOutcome | None:
        await release.wait()
        return await cleanup(entry)

    monkeypatch.setattr(stack.jobs, "_cleanup", held_cleanup)
    try:
        await stack.jobs.request_cancel(before.job_id, adapter_patch={agent_nodes._WORKFLOW_TIMED_OUT_KEY: True})
        assert stack.node_job("@0").status == "cancel_requested"
        # Snapshot the request before the old runtime can publish the terminal cancellation.
        asyncio.get_running_loop().call_soon(release.set)
        await stack.kill()
    finally:
        release.set()

    job = stack.node_job("@0")
    assert job.status == "cancelled"
    assert job.adapter[agent_nodes._WORKFLOW_TIMED_OUT_KEY] is True
    assert delegation_child(job).delegation_id == delegation_child(before).delegation_id
    assert await stack.recover() == [stack.run_id]

    # Read the saved outcome without submitting a call that might immediately retry a safe timeout.
    run = stack.store.get_run(stack.run_id)
    async with stack.engine.condition(run.run_id):
        assert not await nodes_module.reconcile(stack.engine, run, _node(stack), run.epoch)

    node = _node(stack)
    assert node.error is not None
    assert str(node.error["message"]).startswith(agent_nodes._TIMED_OUT)
    if wrote:
        assert (node.state, node.error["kind"], node.error["cause"]) == (
            WorkflowNodeState.INDETERMINATE,
            "indeterminate",
            "timeout",
        )
    else:
        assert node.state is WorkflowNodeState.FAILED
        assert node.error == {"kind": "timeout", "message": agent_nodes._TIMED_OUT}


async def _missing_child_evidence(*_args: object, **_options: object) -> Decoded[None]:
    return Decoded(None)


@pytest.mark.asyncio
async def test_agent_that_cannot_be_continued_and_left_no_record_is_indeterminate(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn whose run cannot be found is not proven to have done nothing: its call is not run again on its own."""
    await _working(stack, after_append=True)
    await _restarted(stack, continued=False)

    monkeypatch.setattr(agent_nodes, "read_child_evidence", _missing_child_evidence)

    with pytest.raises(NodeFailed) as stopped:
        await stack.result("@0", "agent", _PROMPT)
    assert (stopped.value.kind, _node(stack).generation, stack.counting_tool.lines) == ("indeterminate", 1, ["a"])


@pytest.mark.asyncio
async def test_agent_whose_record_is_missing_at_the_restart_is_not_sent_its_prompt_again(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn whose run cannot be found is not proven to have called no tool: nothing continues it or runs it again."""
    await _working(stack, after_append=True)

    async def missing(*_args: object, **_options: object) -> None:
        return None

    monkeypatch.setattr(continuation, "read_child_run", missing)
    monkeypatch.setattr(agent_nodes, "read_child_evidence", _missing_child_evidence)
    await _restarted(stack, calls(tool_call("append", "c2", line="a")), answer("done"))

    with pytest.raises(NodeFailed) as stopped:
        await stack.result("@0", "agent", _PROMPT)
    assert (stopped.value.kind, _node(stack).generation, stack.counting_tool.lines) == ("indeterminate", 1, ["a"])


@pytest.mark.asyncio
async def test_agent_that_cannot_be_continued_before_any_tool_call_runs_again(stack: WorkflowStack) -> None:
    """A turn that had called no tool did nothing: the replay runs its call again, as a new job."""
    await _working(stack, after_append=False)
    first = stack.node_job("@0").job_id

    await _restarted(stack, answer("second try"), continued=False)

    assert await stack.result("@0", "agent", _PROMPT) == "second try"
    assert (_node(stack).generation, stack.node_job("@0").job_id != first) == (2, True)
    assert [job.status for job in _node_jobs(stack) if job.job_id == first] == ["interrupted"]


@pytest_asyncio.fixture
async def recovery_stack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_database: ResolvedStoreDatabase,
) -> AsyncIterator[WorkflowStack]:
    """Exercise the same recovery job path using either real workflow database."""
    with workflow_stack(
        tmp_path,
        database=workflow_database,
        extra_tools=("workflow",),
        require_approval=("run_subagent",),
        other_agents=("helper",),
        delegate_to=("helper",),
    ) as stack:
        await _opened(stack, monkeypatch)
        try:
            yield stack
        finally:
            await stack.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
async def test_agent_proved_unstarted_retries_after_incompatible_amendment(recovery_stack: WorkflowStack) -> None:
    """A queued edit must not make a proved-unstarted agent result mandatory history."""
    stack = recovery_stack
    await _working(stack, after_append=False)
    first = stack.node_job("@0").job_id
    proposal = json.loads(
        await stack.call(
            "workflow_write",
            action="amend",
            run_id=stack.run_id,
            source="def main(args):\n    return 'edited'\n",
            reason="Review",
        ),
    )
    assert proposal["status"] == "queued"
    await _restarted(stack, answer("second try"), continued=False)
    assert stack.store.get_run(stack.run_id).attempt == 2
    assert [job.status for job in _node_jobs(stack) if job.job_id == first] == ["interrupted"]
    assert stack.counting_tool.lines == []
    assert await stack.result("@0", "agent", _PROMPT) == "second try"
    assert (_node(stack).generation, stack.node_job("@0").job_id != first) == (2, True)
    [decision] = stack.store.amendments(stack.run_id)
    assert (decision.status, stack.store.get_run(stack.run_id).revision) == ("rejected", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("seam", ["late", "reopen", "cached"])
async def test_amend_omits_proved_unstarted_agent_across_restart(  # noqa: PLR0915 - one journey through both durable seams
    recovery_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    seam: str,
) -> None:
    """A durable no-call outcome loses its obligation, but its position still joins the preceding group."""
    stack = recovery_stack
    group = {"op": "parallel"}
    members = {"members": ["/0:p0"], "max_concurrent": 1}
    uncached = {"cached": False}

    async def replay_group(continuation: str | None = None) -> None:
        attempt = stack.attempt
        await nodes_module.submit_node(
            stack.engine,
            attempt,
            NodeRequest("@0", "group", group, members),
            continuation=continuation,
        )
        appended = await nodes_module.submit_node(
            stack.engine,
            attempt,
            NodeRequest("/0:p0@0", "tool", _APPEND, uncached),
            continuation=continuation,
        )
        assert (await stack.settled(appended)).result == "appended"

    await replay_group()
    await _working(stack, after_append=False, key="@1")
    proposal = json.loads(
        await stack.call(
            "workflow_write",
            action="amend",
            run_id=stack.run_id,
            source="def main(args):\n    return 'edited'\n",
            reason="Remove the unstarted agent",
        ),
    )
    revision = proposal["id"]
    await _restarted(stack, continued=False)
    await replay_group()
    original = WORKFLOW_INITIAL_CONTINUATION
    request = NodeRequest("@1", "agent", _PROMPT, {})
    if seam == "reopen":
        commit = stack.engine.settle_node

        async def lose_receipt(node: WorkflowNode, epoch: int, **kwargs: object) -> bool:
            written = await commit(node, epoch, **kwargs)
            if written and kwargs.get("abandoned"):
                msg = "Recovery receipt lost after commit."
                raise OSError(msg)
            return written

        with monkeypatch.context() as patch:
            patch.setattr(stack.engine, "settle_node", lose_receipt)
            with pytest.raises(OSError, match="Recovery receipt lost"):
                await nodes_module.submit_node(stack.engine, stack.attempt, request, continuation=original)
        assert _node(stack, "@1").abandoned
        assert stack.store.amendments(stack.run_id)[0].status == "queued"
        await stack.restart(kill=True)
        assert await stack.recover() == [stack.run_id]
        view = Prefix.load(stack.store.protected_nodes(stack.run_id))
        joined = view.closed_parent("/0:p0@1")
        assert joined is not None
        assert (joined.key, joined.generation) == ("@0", _node(stack).generation)
        await replay_group()
    with pytest.raises(amendments.AmendmentControl, match=r"^offer$"):
        await nodes_module.submit_node(stack.engine, stack.attempt, request, continuation=original)
    assert _node(stack, "@1").abandoned
    assert len(_node_jobs(stack)) == 1
    token = f"v:{revision}"
    attempt = stack.attempt
    await replay_group(token)
    with pytest.raises(amendments.AmendmentControl, match=r"^applied$"):
        await nodes_module.finish(stack.engine, attempt, result="edited", error=None, continuation=token)
    assert _node(stack).protected is NodeProtection.SEALED
    assert _node(stack, "@1").protected is NodeProtection.RECOVERING
    cached = NodeRequest("@1", "tool", tool_args("counter", "append", line="after acceptance"), {})
    if seam == "cached":
        await nodes_module.submit_node(stack.engine, attempt, cached, continuation=revision)
        await stack.until(lambda: _node(stack, "@1").state is WorkflowNodeState.COMPLETED)
        assert _node(stack, "@1").protected is NodeProtection.NONE
    await stack.restart(kill=True)
    assert await stack.recover() == [stack.run_id]
    attempt = stack.attempt
    if seam == "cached":
        with pytest.raises(WorkflowRunStoreError, match="omitted protected call n1"):
            await nodes_module.submit_node(stack.engine, attempt, cached, continuation=revision)
        assert stack.counting_tool.lines == ["a", "after acceptance"]
        return
    await replay_group(revision)
    await nodes_module.finish(stack.engine, attempt, result="edited", error=None, continuation=revision)
    done = stack.store.get_run(stack.run_id)
    assert (done.result, done.error, done.attempt) == ("edited", None, 4 if seam == "reopen" else 3)
    assert stack.counting_tool.lines == ["a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
async def test_amend_keeps_interrupted_agent_that_consumed_mail(recovery_stack: WorkflowStack) -> None:
    """A committed automatic-delivery cursor is evidence even when the agent ran no tool."""
    stack = recovery_stack
    await stack.result("@0", "send", {"to": "reviewer", "text": "Read the review."})
    model = stack.child_script([Await(asyncio.Event().wait), *answer("never")])
    args, meta = _PROMPT | {"name": "reviewer"}, {"name": "reviewer"}
    await stack.submit("@1", "agent", args, meta)
    await stack.until(lambda: len(model.requests) == 1)
    node = _node(stack, "@1")
    reader = peers.NodeRef(node.key, node.generation, "reviewer")
    with peers.peek_unread(stack.store, stack.run_id, reader, ("reviewer", "*")) as unread:
        [(seq, delivered)] = unread
        assert delivered["text"] == "Read the review."
    await asyncio.to_thread(peers.ack_unread, stack.store, stack.run_id, reader, (seq,))
    await stack.call(
        "workflow_write",
        action="amend",
        run_id=stack.run_id,
        source="def main(args):\n    return 'omit observed mail'\n",
        reason="Review",
    )
    await _restarted(stack, continued=False)
    await stack.result("@0", "send", {"to": "reviewer", "text": "Read the review."})
    with pytest.raises(NodeFailed, match="before it started a tool call") as interrupted:
        await stack.result("@1", "agent", args, meta)
    assert interrupted.value.kind == "interrupted"
    settled = _node(stack, "@1")
    assert (settled.abandoned, settled.protected, settled.generation) == (False, NodeProtection.RECOVERING, 1)
    with peers.peek_unread(stack.store, stack.run_id, reader, ("reviewer", "*")) as unread:
        assert list(unread) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("evidence", ["inherited", "drained", "unknown"])
async def test_queued_session_turn_distinguishes_inherited_cursor_from_drain(
    recovery_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    evidence: str,
) -> None:
    """Only a complete claim that consumed no new mail can be abandoned on recovery."""
    stack = recovery_stack
    run = stack.store.get_run(stack.run_id)
    stack.store.update_run(run.run_id, run.epoch, max_concurrent=1)
    meta = {"name": "reviewer"}
    await stack.result("@0", "session", meta, meta)
    await stack.result("@1", "send", {"to": "reviewer", "text": "inherited mail"})
    stack.child_script(calls(tool_call("read_peer_messages", "read")), answer("first turn"))
    assert await stack.result("@2", "turn", {"session": "@0", "turn": 1, "message": "first"}, meta) == "first turn"
    await _working(stack, after_append=True, key="@3")
    if evidence == "drained":
        await stack.result("@4", "send", {"to": "reviewer", "text": "new mail"})
    if evidence == "unknown":
        prepare = peers.session_turn_message

        def without_evidence(
            conn: WorkflowConnection,
            node: WorkflowNode,
            *,
            session: WorkflowNode,
            prev_turn: WorkflowNode | None,
            prefix: str,
        ) -> WorkflowNode:
            claimed = prepare(conn, node, session=session, prev_turn=prev_turn, prefix=prefix)
            request = dict(claimed.request)
            del request["effective_message"]
            return replace(claimed, request=request)

        monkeypatch.setattr(nodes_module, "session_turn_message", without_evidence)
    args = {"session": "@0", "turn": 2, "message": "second"}
    assert (await stack.submit("@5", "turn", args, meta)).state == "queued"
    claimed = _node(stack, "@5")
    with stack.store.read_connection() as connection:
        cursor = connection.execute(
            "SELECT seq FROM workflow_cursors WHERE run_id = ? AND reader_key = ? AND reader_generation = ?",
            (stack.run_id, claimed.key, claimed.generation),
        ).fetchone()
    assert cursor is not None
    assert cursor["seq"] == (2 if evidence == "drained" else 1)
    await stack.call(
        "workflow_write",
        action="amend",
        run_id=stack.run_id,
        source="def main(args): return 'edit'",
        reason="Review",
    )
    await _restarted(stack, answer("fresh turn"), continued=False)
    await stack.result("@0", "session", meta, meta)
    await stack.result("@1", "send", {"to": "reviewer", "text": "inherited mail"})
    assert await stack.result("@2", "turn", {"session": "@0", "turn": 1, "message": "first"}, meta) == "first turn"
    with pytest.raises(NodeFailed) as stopped:
        await stack.result("@3", "agent", _PROMPT)
    assert stopped.value.kind == "indeterminate"
    if evidence == "drained":
        await stack.result("@4", "send", {"to": "reviewer", "text": "new mail"})
    settled = _node(stack, claimed.key)
    assert settled.abandoned == (evidence == "inherited")
    if evidence == "inherited":
        assert await stack.result(claimed.key, "turn", args, meta) == "fresh turn"
    else:
        with pytest.raises(NodeFailed) as interrupted:
            await stack.result(claimed.key, "turn", args, meta)
        assert interrupted.value.kind == "interrupted"


async def _unavailable_job(*_args: object, **_kwargs: object) -> None:
    msg = "The job runtime has not admitted this job."
    raise ScriptRuntimeUnavailableError(msg)


async def _resume_with_unread_agent_mail(stack: WorkflowStack, target: str) -> None:
    """Leave a real sender generation and its unacknowledged mail for the next claim."""
    stack.child_script(answer("previous generation"))
    await stack.result(target, "agent", _PROMPT)
    old = _node(stack, target)
    await asyncio.to_thread(
        peers.send,
        stack.store,
        stack.run_id,
        op_id="prior-generation-mail",
        sender=peers.NodeRef(target, old.generation, "agent"),
        to="script",
        text="unread prior output",
    )
    [mail] = peers.all_messages(stack.store, stack.run_id)
    assert not mail["withdrawn"]
    await stack.finish_attempt(result="previous")
    await stack.resume(stack.run_id, rerun=[f"n{old.seq}"])


async def _claim_without_job_admission(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> WorkflowNode:
    """Claim the handle without running it, leaving the old waiter until shutdown."""
    entered = asyncio.Event()

    async def hold_live(*_args: object, on_waiting: object) -> None:
        assert on_waiting is not None  # Recovery uses the real reader after this patch is removed.
        entered.set()
        await asyncio.Event().wait()  # The old live waiter hangs until shutdown.

    with monkeypatch.context() as patch:
        patch.setattr(stack.jobs, "start_spec", _unavailable_job)
        patch.setattr(agent_nodes, "await_child", hold_live)
        with pytest.raises(ScriptRuntimeUnavailableError, match="has not admitted"):
            await stack.submit(target, "agent", _PROMPT)
        await stack.until(entered.is_set)
    node = _node(stack, target)
    assert node.state is WorkflowNodeState.RUNNING
    assert node.handle is not None
    assert not node.handle.dispatched
    assert stack.jobs.retained_job(node.handle.ref) is None
    return node


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("queued", [True, False], ids=["queued", "claimed"])
async def test_scratch_agent_proved_unstarted_can_start_after_restart(
    recovery_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    queued: bool,
) -> None:
    """Recover both real claim shapes from the persisted scratch projection without provisioning a worker."""
    stack = recovery_stack
    target = "@1" if queued else "@0"
    run = stack.store.get_run(stack.run_id)
    if queued:
        stack.store.update_run(run.run_id, run.epoch, max_concurrent=1)
        await _working(stack, after_append=True)
        assert (await stack.submit(target, "agent", _PROMPT)).state == "queued"
    else:
        await _claim_without_job_admission(stack, monkeypatch, target)

    arguments = _PROMPT | {"dedicated_worker": True}
    projected = project_scratch_sandbox(arguments, scratch_placement=True)
    digest = node_digest("agent", arguments)
    wire = wire_digest(NodeRequest(target, "agent", arguments, {}))

    def saved_projection(conn: WorkflowConnection) -> None:
        conn.execute(
            "UPDATE workflow_nodes SET request_json = ?, digest = ?, wire_digest = ? WHERE run_id = ? AND key = ?",
            (json.dumps(projected), digest, wire, run.run_id, target),
        )

    stack.store.write(saved_projection, run_id=run.run_id)
    first = _node(stack, target)
    assert (first.request, first.digest, first.wire_digest) == (arguments | {"sandbox": True}, digest, wire)
    assert (first.handle is None) is queued
    delegated = tool_args("delegate", "run_subagent", task="Do the long task", dedicated_worker=True)
    assert not is_direct_agent(replace(first, digest=node_digest("tool", delegated)))
    proposal = json.loads(
        await stack.call(
            "workflow_write",
            action="amend",
            run_id=stack.run_id,
            source="def main(args):\n    return 'edited'\n",
            reason="Review",
        ),
    )
    await _restarted(stack, continued=False)
    if queued:
        assert _node(stack, target).abandoned
        # The predecessor already made an effect, so replay cannot offer an earlier cut at its key.
        with pytest.raises(NodeFailed) as prior:
            await stack.result("@0", "agent", _PROMPT)
        assert prior.value.kind == "indeterminate"
    revision = proposal["id"]
    with pytest.raises(amendments.AmendmentControl, match=r"^offer$"):
        await nodes_module.submit_node(
            stack.engine,
            stack.attempt,
            NodeRequest(target, "agent", arguments, {}),
            continuation=WORKFLOW_INITIAL_CONTINUATION,
        )
    assert _node(stack, target).abandoned
    token = f"v:{revision}"
    if queued:
        await nodes_module.submit_node(
            stack.engine,
            stack.attempt,
            NodeRequest("@0", "agent", _PROMPT, {}),
            continuation=token,
        )
    new_call = NodeRequest(target, "tool", tool_args("counter", "append", line="after acceptance"), {})
    with pytest.raises(amendments.AmendmentControl, match=r"^applied$"):
        await nodes_module.submit_node(stack.engine, stack.attempt, new_call, continuation=token)
    await nodes_module.submit_node(stack.engine, stack.attempt, new_call, continuation=revision)
    await stack.until(lambda: _node(stack, target).state is WorkflowNodeState.COMPLETED)
    lines = ["a", "after acceptance"] if queued else ["after acceptance"]
    assert (_node(stack, target).generation, stack.counting_tool.lines) == (2, lines)


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("queued", [False, True], ids=["never-admitted", "initial-queue"])
@pytest.mark.parametrize("withdraws_mail", [False, True], ids=["no-withdrawal", "supersedes-mail"])
async def test_pre_dispatch_agent_evidence_allows_retry(
    recovery_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    queued: bool,
    withdraws_mail: bool,
) -> None:
    """A non-admitted job can retry unless replacing its predecessor was already observable."""
    stack = recovery_stack
    target = "@1" if queued else "@0"
    if withdraws_mail:
        await _resume_with_unread_agent_mail(stack, target)
    if queued:
        run = stack.store.get_run(stack.run_id)
        stack.store.update_run(run.run_id, run.epoch, max_concurrent=1)
        await _working(stack, after_append=withdraws_mail)
        assert (await stack.submit(target, "agent", _PROMPT)).state == "queued"
        node = _node(stack, target)
        assert node.handle is None
    else:
        node = await _claim_without_job_admission(stack, monkeypatch, target)
    if withdraws_mail:
        [mail] = peers.all_messages(stack.store, stack.run_id)
        assert mail["withdrawn"]
    await stack.call(
        "workflow_write",
        action="amend",
        run_id=stack.run_id,
        source="def main(args):\n    return 'edited'\n",
        reason="Review",
    )
    turns = (
        [answer("unblocked predecessor"), answer("fresh job")]
        if queued and not withdraws_mail
        else [answer("fresh job")]
    )
    await _restarted(stack, *turns, continued=False)
    if withdraws_mail:
        if queued:
            with pytest.raises(NodeFailed) as stopped:
                await stack.result("@0", "agent", _PROMPT)
            assert stopped.value.kind == "indeterminate"
        with pytest.raises(NodeFailed) as interrupted:
            await stack.result(target, "agent", _PROMPT)
        assert interrupted.value.kind == "interrupted"
        saved = _node(stack, target)
        assert (saved.abandoned, saved.generation) == (False, node.generation)
        return
    if queued:
        assert _node(stack, target).abandoned
        assert await stack.result("@0", "agent", _PROMPT) == "unblocked predecessor"
    assert await stack.result(target, "agent", _PROMPT) == "fresh job"
    assert _node(stack, target).generation == 2
    assert stack.counting_tool.lines == []
    assert stack.store.amendments(stack.run_id)[0].status == "rejected"


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("failure", ["interrupted", "refused"])
async def test_offered_cut_keeps_live_caught_agent_failure(
    recovery_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """A live caller that caught the result must not lose its call from the offered cut."""
    stack = recovery_stack

    async def refused(*_args: object, **_kwargs: object) -> None:
        msg = "The job runtime refused admission."
        raise JobAccessError(msg)

    if failure == "interrupted":
        monkeypatch.setattr(stack.jobs, "start_spec", _unavailable_job)
        with pytest.raises(ScriptRuntimeUnavailableError, match="has not admitted"):
            await stack.submit("@0", "agent", _PROMPT)
    else:
        monkeypatch.setattr(stack.jobs, "start_spec", refused)
    with pytest.raises(NodeFailed) as observed:
        await stack.result("@0", "agent", _PROMPT)
    assert observed.value.kind == failure
    assert not _node(stack).abandoned
    proposal = json.loads(
        await stack.call(
            "workflow_write",
            action="amend",
            run_id=stack.run_id,
            source="def main(args):\n    return 'skipped failure'\n",
            reason="Review",
        ),
    )
    attempt = stack.attempt
    original = WORKFLOW_INITIAL_CONTINUATION
    with pytest.raises(amendments.AmendmentControl, match=r"^offer$"):
        await nodes_module.finish(stack.engine, attempt, result="caught", error=None, continuation=original)
    assert _node(stack).protected is NodeProtection.SEALED
    with pytest.raises(amendments.AmendmentControl, match=r"^rejected$"):
        await nodes_module.finish(
            stack.engine,
            attempt,
            result="skipped failure",
            error=None,
            continuation=f"v:{proposal['id']}",
        )
    await nodes_module.finish(stack.engine, attempt, result="caught", error=None, continuation=original)
    assert stack.store.get_run(stack.run_id).result == "caught"


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("gate", ["awaiting", "slot", "granted"])
async def test_amendment_cannot_omit_an_interrupted_broker_gate(
    recovery_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    gate: str,
) -> None:
    """A real broker approval is observable even if the downstream agent job never ran."""
    stack = recovery_stack
    stack.resolver.hold_approvals = asyncio.Event()
    request = NodeRequest("@0", "tool", tool_args("delegate", "run_subagent", task="Review", agent_name="helper"), {})
    waiter = asyncio.Event()
    run = stack.store.get_run(stack.run_id)
    places = stack.engine.places_for(run)
    if gate == "slot":
        # Fill the real slot pool without introducing a second call into this cut.
        places.working.update(f"test-slot-{i}" for i in range(places.limit))

    async def hold_live(*_args: object, on_waiting: object) -> None:
        assert on_waiting is not None
        waiter.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as patch:
        patch.setattr(stack.jobs, "start_spec", _unavailable_job)
        patch.setattr(agent_nodes, "await_child", hold_live)
        await stack.submit(request.key, request.kind, request.args)
        await stack.until(lambda: stack.resolver.asks == ["delegate.run_subagent"])
        assert _node(stack).state is WorkflowNodeState.WAITING
        if gate != "awaiting":
            stack.resolver.hold_approvals.set()
        if gate == "slot":
            await stack.until(lambda: bool(places.queued))
            queued = _node(stack)
            assert (queued.state, queued.handle) == (WorkflowNodeState.QUEUED, None)
        elif gate == "granted":
            await stack.until(waiter.is_set)
            handle = _node(stack).handle
            assert handle is not None
            assert not handle.dispatched
            assert stack.jobs.retained_job(handle.ref) is None
    proposal = json.loads(
        await stack.call(
            "workflow_write",
            action="amend",
            run_id=stack.run_id,
            source="def main(args):\n    return 'omitted approval'\n",
            reason="Review",
        ),
    )
    await _restarted(stack, continued=False)
    attempt, original = stack.attempt, WORKFLOW_INITIAL_CONTINUATION
    receipt = await nodes_module.submit_node(stack.engine, attempt, request, continuation=original)
    assert receipt.state == "failed"
    assert (_node(stack).generation, _node(stack).abandoned) == (1, False)
    with pytest.raises(amendments.AmendmentControl, match=r"^offer$"):
        await nodes_module.finish(stack.engine, attempt, result="caught", error=None, continuation=original)
    with pytest.raises(amendments.AmendmentControl, match=r"^rejected$"):
        await nodes_module.finish(
            stack.engine,
            attempt,
            result="omitted approval",
            error=None,
            continuation=f"v:{proposal['id']}",
        )
    await nodes_module.finish(stack.engine, attempt, result="caught", error=None, continuation=original)
    assert stack.store.get_run(stack.run_id).result == "caught"


@pytest.mark.asyncio
@pytest.mark.parametrize("seam", ["answer", "admission", "dispatch"])
async def test_stop_intent_does_not_launch_a_schema_correction(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    seam: str,
) -> None:
    """Stop wins before an outcome, at budget admission, and while persisting a dispatch handle."""
    reply, revoking, revoked = asyncio.Event(), asyncio.Event(), asyncio.Event()
    correcting, admit = asyncio.Event(), asyncio.Event()
    revoke, check_budget = stack.scripts.revoke, agent_nodes._admit_node_budget

    async def held_revoke(run_id: str, *, reason: str) -> None:
        revoking.set()
        await revoked.wait()
        await revoke(run_id, reason=reason)

    async def held_admission(
        engine: WorkflowEngine,
        run: WorkflowRun,
        node: WorkflowNode,
        *,
        is_correction: bool,
    ) -> tuple[RunCostBudget | None, str | None]:
        if seam == "admission" and is_correction:
            correcting.set()
            await admit.wait()
        return await check_budget(engine, run, node, is_correction=is_correction)

    monkeypatch.setattr(stack.scripts, "revoke", held_revoke)
    monkeypatch.setattr(agent_nodes, "_admit_node_budget", held_admission)
    dispatch = HeldWrite(stack.store, "save_dispatched", monkeypatch, lambda node, _: node.links.get("turn") == 2)
    model = stack.child_script([Await(reply.wait), *answer("wrong")], answer('{"ok": true}'))
    schema = {"type": "object", "required": ["ok"]}
    await stack.submit("@0", "agent", _PROMPT | {"schema": schema})
    await stack.until(lambda: len(model.requests) == 1)
    if seam != "answer":
        reply.set()
        if seam == "dispatch":
            await dispatch.reached()
        else:
            await stack.until(correcting.is_set)
    stopping = asyncio.create_task(stack.engine.cancel(stack.run_id, reason="Stop before correction"))
    try:
        await stack.until(revoking.is_set)
        reply.set()
        admit.set()
        if seam == "dispatch":
            await dispatch.release()
        await stack.until(lambda: _node(stack).state not in (WorkflowNodeState.RUNNING, WorkflowNodeState.WAITING))
        expected = WorkflowNodeState.CANCELLED if seam == "answer" else WorkflowNodeState.FAILED
        assert (len(_node_jobs(stack)), len(model.requests), _node(stack).state) == (1, 1, expected)
    finally:
        revoked.set()
        await stopping


@pytest.mark.asyncio
async def test_agent_of_a_run_that_was_cancelled_while_jobs_were_off_is_not_continued(stack: WorkflowStack) -> None:
    """A run that ended could not stop a job it could not reach: the job ends when it would go on, and runs nothing.

    Nobody could read what the job's turn had done either, so its call is not one to run again unasked.
    """
    await _working(stack, after_append=False)
    job_id = stack.node_job("@0").job_id
    stack.has_jobs = False
    await stack.engine.cancel(stack.run_id, reason="Stopped.")
    stack.has_jobs = True
    assert (_node(stack).state, stack.node_job("@0").status) == (WorkflowNodeState.INDETERMINATE, "running")

    await stack.restart()
    model = stack.child_script(answer("must not be asked"))
    await stack.continue_agents()

    await wait_for_status(stack.jobs, job_id, "interrupted")
    assert (model.requests, stack.store.get_run(stack.run_id).state) == ([], WorkflowRunState.CANCELLED)


@pytest.mark.asyncio
async def test_departed_workflow_jobs_room_cannot_restart_a_cached_owner(  # noqa: PLR0915 - one workflow restart.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown membership holds the workflow; confirmed departure stops it even if maintenance still sees the cache."""
    monkeypatch.setattr(manager_module, "background_script_supervision_supported", lambda: True)
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack:
        stack.continues = job_coordinator_module._continues
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        try:
            source = "def main(args):\n    return None\n"
            handle = json.loads(await stack.call("workflow_write", action="start", source=source))
            stack.run_id = handle["run_id"]
            await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)
            await _working(stack, after_append=False)
            child_id = stack.node_job("@0").job_id
            attempt = stack.store.get_run(stack.run_id).attempt
            await stack.restart(kill=True)
            model = stack.child_script(answer("must not be asked"))

            config, room_id = stack.context.config, stack.context.room_id
            config.matrix_sync = MatrixSyncConfig(mode="sliding")
            coordinator = stopped_job_coordinator(stack.jobs, config, stack.context.runtime_paths, stack.context)
            recipient = coordinator.bot_provider("watcher")
            assert recipient is not None
            assert recipient.client is not None
            cached_room = nio.MatrixRoom(room_id, "@watcher:test")
            recipient.client.rooms = {room_id: cached_room}
            recipient.observed_sliding_join.return_value = False
            roster = AsyncMock(return_value=None)
            recipient.current_joined_room_ids = roster
            stack.engine.owner_access = lambda _run: stack.context if bot_in_room(recipient, room_id) else "revoked"
            waiting = {job.job_id: job for job in stack.jobs.awaiting_continuation()}
            owner = waiting[handle["job_id"]]
            assert set(waiting) == {owner.job_id, child_id}

            await coordinator._continue_stopped_jobs(stack.jobs)
            await asyncio.gather(*coordinator._room_roster_probes.values())
            await coordinator._continue_stopped_jobs(stack.jobs)
            assert await stack.recover() == []
            assert {job.job_id for job in stack.jobs.awaiting_continuation()} == set(waiting)
            assert stack.store.get_run(stack.run_id).attempt == attempt

            roster.return_value = frozenset()
            # Let maintenance encounter the stopped owner before the child gets its own next continuation decision.
            await coordinator._continue_stopped_job(stack.jobs, owner)
            await asyncio.gather(*coordinator._room_roster_probes.values())
            await coordinator._continue_stopped_job(stack.jobs, owner)
            assert [job.job_id for job in stack.jobs.awaiting_continuation()] == [child_id]
            assert recipient.client.rooms[room_id] is cached_room
            assert bot_in_room(recipient, room_id) is True

            assert await stack.maintain() == []
            run = stack.store.get_run(stack.run_id)
            assert (run.state, run.attempt) == (WorkflowRunState.CANCELLED, attempt)
            await wait_for_status(stack.jobs, owner.job_id, "cancelled")
            await wait_for_status(stack.jobs, child_id, "cancelled")
            assert stack.scripts.launched == []
            assert model.requests == []
        finally:
            await stack.close()


@pytest.mark.asyncio
async def test_agent_of_a_run_whose_job_was_stopped_is_not_continued(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Stop of the run's job wins over the restart: its agent is not continued before the run itself is cancelled."""
    monkeypatch.setattr(manager_module, "background_script_supervision_supported", lambda: True)
    handle = json.loads(await stack.call("workflow_write", action="start", source="def main(args):\n    return None\n"))
    stack.run_id = handle["run_id"]
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)
    await _working(stack, after_append=False)
    job_id = stack.node_job("@0").job_id

    await stack.restart(kill=True)
    # Arranged, not played: a primary that died with only the Stop of the run's job saved leaves that job cancelled
    # at the next start, and the run and its call as they were until the run's own pass.
    entry = stack.jobs._entries[handle["job_id"]]
    entry.job = replace(entry.job, status="cancelled")
    assert _node(stack).state is WorkflowNodeState.RUNNING
    model = stack.child_script(calls(tool_call("append", "c1", line="after stop")), answer("must not be asked"))

    await stack.continue_agents()

    await wait_for_status(stack.jobs, job_id, "interrupted")
    assert (model.requests, stack.counting_tool.lines) == ([], [])


@pytest.mark.asyncio
@pytest.mark.parametrize("after_append", [False, True])
async def test_replay_that_reaches_the_call_before_its_job_was_continued_waits_for_that_decision(
    stack: WorkflowStack,
    after_append: bool,
) -> None:
    """The replay attaches to no job that still waits to be continued: how that job goes on decides the call.

    So a job that then cannot be continued ends the call as it would have before the replay: a turn that called no
    tool runs again as the next agent, and one that had is indeterminate. The run does not fail for the order.
    """
    await _working(stack, after_append=after_append)
    await stack.restart()
    stack.child_script(answer("second try"))
    assert await stack.recover() == [stack.run_id]

    with pytest.raises(ScriptRuntimeUnavailableError, match="has not been continued yet"):
        await stack.submit("@0", "agent", _PROMPT)
    assert _node(stack).state is WorkflowNodeState.RUNNING
    await stack.continue_agents(joined=False)

    if after_append:
        with pytest.raises(NodeFailed) as stopped:
            await stack.result("@0", "agent", _PROMPT)
        assert (stopped.value.kind, _node(stack).generation) == ("indeterminate", 1)
    else:
        assert await stack.result("@0", "agent", _PROMPT) == "second try"
        assert _node(stack).generation == 2
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
async def test_expired_card_denies_the_call_and_the_child_goes_on(gated: WorkflowStack) -> None:
    """A card nobody answered is a denial of that call, as for every subagent; the engine sets no deadline of its own."""
    cards: JobApprovalCards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "c1", line="a")), answer("not sent"))
    cards.decision.set_result(BackgroundApprovalDecision("expired", "Nobody answered."))

    assert await gated.result("@0", "agent", _PROMPT) == "not sent"

    assert (gated.counting_tool.lines, _node(gated).state) == ([], WorkflowNodeState.COMPLETED)


@pytest.mark.asyncio
async def test_script_tool_approval_shows_the_node_and_the_run_waiting(gated: WorkflowStack) -> None:
    """While a script's own tool call waits for a person, its node and its run say so; the approved call runs once."""
    gated.resolver.hold_approvals = asyncio.Event()
    receipt = await gated.submit("@0", "tool", _APPEND)
    await gated.until(lambda: gated.store.get_run(gated.run_id).state is WorkflowRunState.WAITING)

    node = _node(gated)
    assert (node.state, node.waiting_on, gated.counting_tool.lines) == (WorkflowNodeState.WAITING, "approval", [])
    assert (await nodes_module.node_receipt(gated.engine, gated.attempt, receipt.id, wait=0)).state == "waiting"
    gated.resolver.hold_approvals.set()

    assert await gated.result("@0", "tool", _APPEND) == "appended"
    assert (gated.counting_tool.lines, _node(gated).waiting_on) == (["a"], None)
    assert gated.store.get_run(gated.run_id).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
async def test_script_tool_approval_after_restart_asks_again_and_runs_once(gated: WorkflowStack) -> None:
    """A call that waited for a person when the primary stopped never ran: the replay asks again, as a new call."""
    gated.resolver.hold_approvals = asyncio.Event()
    await gated.submit("@0", "tool", _APPEND)
    await gated.until(lambda: _node(gated).state is WorkflowNodeState.WAITING)

    await gated.restart(kill=True)
    assert await gated.recover() == [gated.run_id]

    assert await gated.result("@0", "tool", _APPEND) == "appended"
    assert (_node(gated).generation, gated.counting_tool.lines) == (2, ["a"])
    assert gated.resolver.asks == ["counter.append"]


@pytest.mark.asyncio
async def test_job_that_ended_while_mindroom_was_down_is_read_once_it_is_up(stack: WorkflowStack) -> None:
    """An agent whose answer was saved by its job, and not yet by its node, is not asked again after a restart."""
    gate = asyncio.Event()
    stack.child_script([Await(gate.wait), *answer("just in time")])
    await stack.submit("@0", "agent", _PROMPT)
    await stack.engine.close()
    gate.set()
    await wait_for_status(stack.jobs, stack.node_job("@0").job_id, "completed")

    await stack.restart()
    assert await stack.recover() == [stack.run_id]

    receipt = await stack.submit("@0", "agent", _PROMPT)
    assert (receipt.state, receipt.result, _node(stack).generation, len(_node_jobs(stack))) == (
        "completed",
        "just in time",
        1,
        1,
    )


@pytest.mark.asyncio
async def test_restart_before_first_tool_call_keeps_schema_instruction(stack: WorkflowStack) -> None:
    """A structured agent restarted before its first tool call still receives its schema instruction."""
    schema = {"type": "object", "properties": {"verdict": {"type": "string"}}, "required": ["verdict"]}
    request: dict[str, object] = {"prompt": "Classify this item.", "schema": schema}
    stack.child_script([Await(asyncio.Event().wait), *answer("never")])
    await stack.submit("@0", "agent", request)
    await stack.until(lambda: len(stack.models["watcher"].requests) == 1)

    await _restarted(stack, answer('```json\n{"verdict": "ok"}\n```'))

    assert await stack.result("@0", "agent", request) == {"verdict": "ok"}
    assert schema_prompt("Classify this item.", schema) in _sent(stack)
    assert "verdict" not in json.dumps(stack.node_job("@0").adapter)
