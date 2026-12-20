"""Live amendment and recovery through the real worker, SDK, gateway and stores."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta, tzinfo
from functools import partial
from typing import TYPE_CHECKING

import pytest
from fastapi.responses import JSONResponse

from mindroom.config.models import ModelPricing
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.workflow_runs import amendments, nodes, peers
from mindroom.workflow_runs.interactions import ask_child_question
from mindroom.workflow_runs.models import NodeProtection, WorkflowNode, WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.saved import save_source
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.test_workflow_local_integration import _kill_at, _start_job
from tests.test_workflow_local_integration import local_stack as local_stack  # noqa: PLC0414 - pytest fixture
from tests.test_workflow_local_integration import parity_stack as parity_stack  # noqa: PLC0414 - pytest fixture
from tests.tool_job_helpers import wait_for_status
from tests.workflow_helpers import CallFailed, HeldWrite

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from starlette.types import Receive, Scope, Send

    from mindroom.script_runs.broker import ScriptToolBroker, ScriptToolCallRequest
    from mindroom.script_runs.models import ScriptCallRecord, ScriptRunRecord
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import NodeReceipt, NodeRequest
    from tests.fakes.scripted_model import ScriptedModel
    from tests.test_workflow_local_integration import LocalWorkflowStack

pytestmark = pytest.mark.skipif(
    not background_script_supervision_supported(),
    reason="Local workflow runs require process supervision.",
)


def _hold_tool(stack: LocalWorkflowStack, *, line: str | None = None) -> tuple[asyncio.Event, asyncio.Event]:
    reached, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        if line is None or stack.counting_tool.lines[-1] == line:
            reached.set()
            await release.wait()

    stack.counting_tool.after_effect = hold
    return reached, release


async def _amend(stack: LocalWorkflowStack, run_id: str, *, source: str, reason: str) -> dict[str, str]:
    return json.loads(await stack.call("workflow_write", action="amend", run_id=run_id, source=source, reason=reason))


@pytest.mark.asyncio
@pytest.mark.parametrize("matches", [False, True], ids=["reject-changed-write", "append-before-review"])
async def test_amend_before_next_root_call(
    local_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    matches: bool,
) -> None:
    """The cut keeps the prior charge and uncached write, whether the edit applies or not."""
    local_stack.context.config.models["default"].pricing = ModelPricing(input=1, output=2)
    local_stack.engine.agents = local_stack._agents
    model = local_stack.child_script(answer("ready", usage(250_000, 0)))
    local_stack.script_agents(monkeypatch)
    reached, release = _hold_tool(local_stack)
    original = """\
from mindroom.workflow import agent, parallel, tool

def main(args):
    agent("Prepare for review")
    tool("counter", "append", cached=False, line=args.pop("line"))
    tool("counter", "append", line="review")
    return "original report"
"""
    run = await local_stack.start(original, args={"line": "test"}, max_cost_usd=1.25)
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await reached.wait()
        assert local_stack.store.usage_summary(run.run_id).totals["cost_usd"] == 0.25
        candidate = original.replace(
            '    tool("counter", "append", line="review")',
            '    parallel([lambda: tool("counter", "append", line="benchmark"), '
            'lambda: tool("counter", "append", line="audit")])\n'
            '    tool("counter", "append", line="review")',
        ).replace(
            '"original report"',
            '"review report"',
        )
        if not matches:
            candidate = candidate.replace('args.pop("line")', '"changed"')
        receipt = await _amend(
            local_stack,
            run.run_id,
            source=candidate,
            reason="Benchmark before review",
        )
        assert receipt["status"] == "queued"
    finally:
        release.set()
    done = await local_stack.engine.wait(run.run_id)
    assert (done.run_id, done.script_run_id, done.attempt, done.owner) == (
        run.run_id,
        run.script_run_id,
        run.attempt,
        run.owner,
    )
    assert done.state is WorkflowRunState.COMPLETED
    assert done.max_cost_usd == 1.25
    assert done.result == ("review report" if matches else "original report")
    first, *checks, last = local_stack.counting_tool.lines
    assert (first, last) == ("test", "review")
    assert sorted(checks) == (["audit", "benchmark"] if matches else [])
    status = json.loads(await local_stack.call("workflow_read", action="get", run_id=run.run_id))
    used = status["usage"]
    assert (used["cost_usd"], used["attempt_cost_usd"], len(model.requests)) == (0.25, 0.25, 1)
    [decision] = status["amendments"]
    assert decision["status"] == ("applied" if matches else "rejected")
    assert decision["id"] == receipt["id"]
    assert "source" not in decision


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["none", "old-wait", "sdk-ask"])
async def test_amendment_transcript_distinguishes_sdk_and_agent_questions(
    local_stack: LocalWorkflowStack,
    change: str,
) -> None:
    """Replay the real SDK question, not questions asked inside its completed tool/agent work."""
    source = """\
from mindroom.workflow import ask_user, tool


def main(args):
    tool("counter", "append", cached=False, line="test")
    answer = ask_user("Review now?")
    return ["original", answer]
"""
    got_child_answer: list[str] = []

    async def ask_during_tool() -> None:
        parent = local_stack.store.get_node(local_stack.run_id, "@0")
        assert parent is not None
        got_child_answer.append(await ask_child_question(local_stack.engine, parent.run_id, parent, "Child?", None))

    async def question(key: str | None) -> WorkflowNode:
        def posted() -> WorkflowNode | None:
            return next(
                (
                    node
                    for node in local_stack.store.nodes(run.run_id)
                    if node.kind == "ask"
                    and node.state is WorkflowNodeState.WAITING
                    and (node.key == key if key is not None else "?" in node.key)
                    and "event_id" in node.links
                ),
                None,
            )

        await local_stack.until(posted)
        node = posted()
        assert node is not None
        return node

    local_stack.counting_tool.after_effect = ask_during_tool
    local_stack.show()
    run = await local_stack.start(source)
    child = await question(None)
    candidate = source.replace('"original"', '"amended"')
    if change == "sdk-ask":
        candidate = candidate.replace("Review now?", "Different question?")
    assert child.wire_digest is None
    assert await local_stack.engine.answer(run.run_id, child.key, child.generation, "Proceed")
    sdk = await question("@1")
    assert sdk.wire_digest is not None
    if change == "old-wait":
        # A question abandoned by an earlier attempt has no live caller or effect to join.
        local_stack.store.put_node(replace(child, key="@0?1:000000000000", attempt=0), run.epoch)
    await local_stack.call("workflow_write", action="amend", run_id=run.run_id, source=candidate, reason="Review")
    assert [item.status for item in local_stack.store.amendments(run.run_id)] == ["queued"]
    assert await local_stack.engine.answer(run.run_id, sdk.key, sdk.generation, "Yes")

    done = await local_stack.engine.wait(run.run_id)
    [decision] = local_stack.store.amendments(run.run_id)
    assert (done.result, decision.status) == (
        (["original", "Yes"], "rejected") if change == "sdk-ask" else (["amended", "Yes"], "applied")
    )
    if change == "sdk-ask":
        assert "changed original call" in (decision.detail or "")
    assert local_stack.counting_tool.lines == ["test"]
    assert got_child_answer == ["Proceed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("restart", ["unamended", "queued", "reattach"])
async def test_inbox_wait_rejoins_before_an_amendment_is_offered(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    restart: str,
) -> None:
    """Resume the real worker's wait and do not consume later mail while validating its settled read."""
    stack = parity_stack
    source = """\
from mindroom.workflow import inbox


def main(args):
    first = [message["text"] for message in inbox(60)["messages"]]
    return ["original", first]
"""
    if restart == "unamended":
        save_source(stack.context.agent_workspace_root(create=True), "read_mail", source)
        source = 'from mindroom.workflow import run\n\ndef main(args): return run("read_mail", args)\n'
    handle = await _start_job(stack, source)
    run_id = stack.run_id

    def waiting(attempt: int) -> bool:
        return any(
            node.kind == "inbox" and node.attempt == attempt and node.state is WorkflowNodeState.WAITING
            for node in stack.store.nodes(run_id)
        )

    await stack.until(lambda: waiting(1))
    if restart != "unamended":
        edited = source.replace(
            'return ["original", first]',
            'return ["edited", first, [message["text"] for message in inbox()["messages"]]]',
        )
        assert (await _amend(stack, run_id, source=edited, reason="Review"))["status"] == "queued"
        submit = nodes.submit_node

        async def later_mail(
            engine: WorkflowEngine,
            attempt: ScriptRunRecord,
            request: NodeRequest,
            *,
            continuation: str | None = None,
        ) -> NodeReceipt:
            if request.key == "@0" and continuation and continuation.startswith("v:"):
                await asyncio.to_thread(
                    peers.send,
                    stack.store,
                    run_id,
                    op_id="later-peer-mail",
                    sender=peers.NodeRef("!test", 1, "reviewer"),
                    to="script",
                    text="next",
                )
            return await submit(engine, attempt, request, continuation=continuation)

        monkeypatch.setattr(nodes, "submit_node", later_mail)
    count = 3 if restart == "reattach" else 2
    for attempt in range(2, count + 1):
        await stack.restart(kill=True)
        await stack.next_primary()
        await stack.until(lambda: waiting(attempt) or stack.store.get_run(run_id).finished_at is not None)  # noqa: B023
        assert waiting(attempt), "The original call must still be waiting on the restarted worker."
        if restart != "unamended":
            [receipt] = stack.store.amendments(run_id)
            assert receipt.status == "queued"
    await stack.call("workflow_write", action="steer", run_id=run_id, message="steered")
    done = await stack.engine.wait(run_id)
    await wait_for_status(stack.jobs, handle["job_id"], "completed")
    if restart == "unamended":
        assert (done.result, done.attempt) == (["original", ["steered"]], count)
    else:
        [decision] = stack.store.amendments(run_id)
        assert (done.result, decision.status) == (["edited", ["steered"], ["next"]], "applied")
        assert [node.generation for node in stack.store.nodes(run_id)] == [1, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
async def test_queued_first_session_turn_runs_after_restart(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session claim without a read or a job does not force a synthetic failure into the recovered group."""
    stack = parity_stack
    stack.engine.agents = stack._agents
    stack.child_script([Await(asyncio.Event().wait), *answer("never")])
    stack.script_agents(monkeypatch)
    source = """\
from mindroom.workflow import parallel, spawn


def main(args):
    left, right = spawn("left"), spawn("right")
    return ["original", parallel([lambda: left.ask("left"), lambda: right.ask("right")])]
"""
    handle = await _start_job(stack, source, max_concurrent=1)
    run_id = stack.run_id

    def queued_turn() -> WorkflowNode | None:
        return next(
            (n for n in stack.store.nodes(run_id) if n.kind == "turn" and n.state is WorkflowNodeState.QUEUED),
            None,
        )

    await stack.until(lambda: queued_turn() and len(stack.models["watcher"].requests) == 1)
    queued = queued_turn()
    assert queued is not None
    assert queued.handle is None
    assert queued.request["effective_message"] == queued.request["message"]
    receipt = await _amend(stack, run_id, source=source.replace('"original"', '"edited"'), reason="Review")
    assert receipt["status"] == "queued"
    await stack.restart(kill=True)
    stack.engine.agents = stack._agents
    model = stack.child_script(answer("first available reply"), answer("second available reply"))
    await stack.next_primary()
    done = await stack.engine.wait(run_id)
    [decision] = stack.store.amendments(run_id)
    assert (done.error, decision.status, done.attempt) == (None, "applied", 2)
    assert done.result[0] == "edited"
    assert sorted(done.result[1]) == ["first available reply", "second available reply"]
    saved = stack.store.get_node(run_id, queued.key)
    assert saved is not None
    assert (saved.generation, saved.state) == (2, WorkflowNodeState.COMPLETED)
    assert len(model.requests) == 2
    await wait_for_status(stack.jobs, handle["job_id"], "completed")


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
async def test_orphan_sleep_does_not_block_amendment_before_review(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An uncached list can lose its sleeping branch on ordinary recovery; edit the rest, not the orphan."""
    stack = parity_stack
    stack.show()
    stack.counting_tool.answers[:] = [["one"], []]
    at_cut, release = tmp_path / "at-cut", tmp_path / "release"
    old_engine, poll_receipt = stack.engine, nodes.node_receipt
    polling, release_poll = asyncio.Event(), asyncio.Event()
    timer_now = datetime.now(UTC)

    class TimerClock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> TimerClock:
            return cls.fromtimestamp(timer_now.timestamp(), tz)

    monkeypatch.setattr(nodes, "datetime", TimerClock)

    async def hold_old_sleep(
        engine: WorkflowEngine,
        attempt: ScriptRunRecord,
        node_id: str,
        *,
        wait: float,
        known_state: str | None = None,
        continuation: str | None = None,
    ) -> NodeReceipt:
        if engine is old_engine and attempt.workflow_run_id is not None:
            node = await asyncio.to_thread(engine.store.node_by_id, attempt.workflow_run_id, node_id)
            if node is not None and node.kind == "sleep":
                polling.set()
                await release_poll.wait()
                msg = "The old listener was stopped."
                raise ScriptRuntimeUnavailableError(msg)
        return await poll_receipt(
            engine,
            attempt,
            node_id,
            wait=wait,
            known_state=known_state,
            continuation=continuation,
        )

    monkeypatch.setattr(nodes, "node_receipt", hold_old_sleep)
    source = """\
from pathlib import Path
import time
from mindroom.workflow import ask_user, foreach, sleep, tool


def main(args):
    foreach(tool("counter", "answer", cached=False), lambda item: sleep(3))
    Path(args["at_cut"]).touch()
    while not Path(args["release"]).exists():
        time.sleep(0.01)
    return ask_user("Old review?")
"""
    await _start_job(stack, source, args={"at_cut": str(at_cut), "release": str(release)})
    run_id = stack.run_id

    def waiting(kind: str) -> WorkflowNode | None:
        return next(
            (n for n in stack.store.nodes(run_id) if n.kind == kind and n.state is WorkflowNodeState.WAITING),
            None,
        )

    try:
        await asyncio.wait_for(polling.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        orphan = waiting("sleep")
        assert orphan is not None
        assert not orphan.protected
        await stack.restart(kill=True)
        timer_now = datetime.fromisoformat(orphan.links["wake_at"]) + timedelta(seconds=1)
        await stack.next_primary()
    finally:
        release_poll.set()
    await stack.until(at_cut.exists)
    assert (stack.counting_tool.calls, stack.store.get_run(run_id).attempt) == (2, 2)
    saved = waiting("sleep")
    assert saved is not None
    assert nodes.sleep_remaining(saved) < 0
    assert (saved.key, saved.attempt, saved.generation, saved.links) == (
        orphan.key,
        orphan.attempt,
        orphan.generation,
        orphan.links,
    )
    receipt = await _amend(stack, run_id, source=source.replace("Old review?", "New review?"), reason="Review")
    assert receipt["status"] == "queued"
    release.touch()
    await stack.until(lambda: waiting("ask"))
    review = waiting("ask")
    assert review is not None
    [decision] = stack.store.amendments(run_id)
    assert (decision.status, review.request["question"], waiting("sleep")) == ("applied", "New review?", saved)
    assert await stack.engine.answer(run_id, review.key, review.generation, "approved")
    assert (await stack.engine.wait(run_id)).result == "approved"


_FAN_OUT_PREFIX = """\
from mindroom.workflow import ToolError, parallel, run, tool


def check():
    try:
        tool("counter", "fail_once", cached=False)
    except ToolError:
        pass
    return len(tool("counter", "text", size=8_400_000))


def test():
    return tool("counter", "append", cached=False, line="test")


def main(args):
    try:
        results = parallel([check, test], max_concurrent=1)
        return [results, run("sub", args)]
    finally:
        tool("counter", "append", line="old cleanup")
"""


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["added", "omitted", "changed", "valid"])
async def test_amendment_replays_a_joined_group_and_saved_pin(local_stack: LocalWorkflowStack, change: str) -> None:
    """Reject any changed descendant; replay failures, spills and pinned files without redispatching them."""
    reached, release = _hold_tool(local_stack, line="inspect")
    workspace = local_stack.context.agent_workspace_root(create=True)
    save_source(
        workspace,
        "sub",
        'from mindroom.workflow import tool\n\ndef main(args):\n    return tool("counter", "append", cached=False, line="inspect")\n',
    )
    # The next new root call is in a finally block: an accepted handoff must fence even cleanup.
    run = await local_stack.start(_FAN_OUT_PREFIX, args={"a": 1})
    try:
        await local_stack.until(reached.is_set)
        (workspace / "workflows" / "sub.py").unlink()
        prefix = _FAN_OUT_PREFIX.split("def main(args):", maxsplit=1)[0]
        if change == "added":
            prefix = prefix.replace(
                "    return len",
                '    tool("counter", "append", line="unexpected")\n    return len',
            )
        elif change == "omitted":
            prefix = prefix.replace('    return len(tool("counter", "text", size=8_400_000))', "    return 8_400_000")
        elif change == "changed":
            prefix = prefix.replace('line="test"', 'line="changed"')
        candidate = (
            prefix
            + """\
def main(args):
    results = parallel([check, test], max_concurrent=1)
    old_result = run("sub", args)
    parallel([lambda: tool("counter", "append", line="benchmark")])
    return [results, old_result, "review"]
"""
        )
        receipt = await _amend(
            local_stack,
            run.run_id,
            source=candidate,
            reason="benchmarks",
        )
        assert receipt["status"] == "queued"
    finally:
        release.set()
    done = await local_stack.engine.wait(run.run_id)
    assert done.error is None
    expected = [[8_400_000, "appended"], "appended"]
    assert done.result == ([*expected, "review"] if change == "valid" else expected), local_stack.store.amendments(
        run.run_id,
    )
    assert local_stack.counting_tool.lines == ["test", "inspect", "benchmark" if change == "valid" else "old cleanup"]
    assert local_stack.counting_tool.failures == 1
    assert any(node.result_file is not None for node in local_stack.store.nodes(run.run_id))


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpoint", ["prefix", "suffix"])
async def test_accepted_prefix_survives_restart_but_explicit_resume_can_rerun_it(
    local_stack: LocalWorkflowStack,
    tmp_path: Path,
    checkpoint: str,
) -> None:
    """The accepted source replays the same module name and checkpoint without rerunning its sealed prefix."""
    reached, release = _hold_tool(local_stack)
    marker = tmp_path / "accepted"
    save_checkpoint = '    state.set("checkpoint", __name__)\n'
    original = """\
from mindroom.workflow import state, tool

def main(args):
    tool("counter", "append", cached=False, line="write")
    return "original"
"""
    if checkpoint == "prefix":
        original = original.replace("def main(args):\n", "def main(args):\n" + save_checkpoint)
    handle = await _start_job(local_stack, original, args={"marker": str(marker)})
    run_id = local_stack.run_id
    try:
        await local_stack.until(reached.is_set)
        original_run = local_stack.store.get_run(run_id)
        candidate = "from pathlib import Path\nimport time\n" + original.replace(
            '    return "original"',
            """\
    tool("counter", "append", cached=False, line="unprotected")
    marker = Path(args["marker"])
    if not marker.exists():
        marker.touch()
        time.sleep(600)
    tool("counter", "append", line="benchmark")
    return state.get_versioned("checkpoint")
""",
        )
        if checkpoint == "suffix":
            candidate = candidate.replace("    marker =", save_checkpoint + "    marker =")
        receipt = await _amend(
            local_stack,
            run_id,
            source=candidate,
            reason="benchmarks",
        )
    finally:
        release.set()
    await local_stack.until(lambda: marker.exists() or local_stack.store.get_run(run_id).finished_at is not None)
    accepted = local_stack.store.get_run(run_id)
    assert (accepted.revision, accepted.source, accepted.finished_at) == (receipt["id"], candidate, None)

    await local_stack.restart(kill=True)
    await local_stack.next_primary()
    await wait_for_status(local_stack.jobs, handle["job_id"], "completed")
    recovered, nodes = local_stack.status(run_id)
    assert (recovered.attempt, recovered.owner, recovered.job_id, recovered.result) == (
        2,
        original_run.owner,
        original_run.job_id,
        {"found": True, "value": "__workflow__", "version": 1},
    )
    assert local_stack.counting_tool.lines == ["write", "unprotected", "unprotected", "benchmark"]
    write = nodes[1] if checkpoint == "prefix" else nodes[0]
    saved = nodes[0] if checkpoint == "prefix" else nodes[2]
    assert write.protected
    assert (write.generation, write.attempt, saved.generation, saved.attempt) == (1, 2, 1, 2)

    resume = json.loads(
        await local_stack.call("workflow_write", action="resume", run_id=run_id, rerun=[f"n{write.seq}"]),
    )
    await wait_for_status(local_stack.jobs, resume["job_id"], "completed")
    assert local_stack.counting_tool.lines[-3:] == ["write", "unprotected", "benchmark"]
    assert local_stack.store.get_run(run_id).revision is None


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_review", [False, True], ids=["node", "saved-source"])
async def test_amendment_precedes_explicit_rerun_of_root_call(
    local_stack: LocalWorkflowStack,
    saved_review: bool,
) -> None:
    """A cached result joins the prefix but an older row cannot stand in for a new dispatch or source refresh."""
    prefix = """\
from mindroom.workflow import run, tool


def main(args):
    tool("counter", "append", cached=False, line="test")
    tool("counter", "append", line="reusable")
"""
    review = 'tool("counter", "append", line="old review")'
    workspace = local_stack.context.agent_workspace_root(create=True)
    child_source = f"from mindroom.workflow import tool\n\ndef main(args):\n    {review}\n"
    if saved_review:
        save_source(workspace, "review", child_source)
    original = prefix + ('    run("review")\n' if saved_review else f"    {review}\n")
    handle = await _start_job(local_stack, original)
    run_id = local_stack.run_id
    await wait_for_status(local_stack.jobs, handle["job_id"], "completed")
    old_review = local_stack.store.get_node(run_id, "@2")
    assert old_review is not None
    if saved_review:
        (workspace / "workflows" / "review.py").write_text(child_source.replace("old review", "refreshed review"))

    reached, release = _hold_tool(local_stack, line="test")
    resumed = json.loads(
        await local_stack.call("workflow_write", action="resume", run_id=run_id, rerun=[f"n{old_review.seq}"]),
    )
    try:
        await local_stack.until(reached.is_set)
        marked = local_stack.store.get_node(run_id, "@2")
        assert marked is not None
        assert (marked.attempt, marked.stale, marked.digest) == (1, False, "")
        receipt = await _amend(
            local_stack,
            run_id,
            reason="Benchmark before review",
            source=prefix + '    tool("counter", "append", line="benchmark")\n    return "amended review"\n',
        )
        assert receipt["status"] == "queued"
    finally:
        release.set()

    await wait_for_status(local_stack.jobs, resumed["job_id"], "completed")
    done = local_stack.store.get_run(run_id)
    assert (done.attempt, done.result, done.revision) == (2, "amended review", receipt["id"])
    assert local_stack.counting_tool.lines == ["test", "reusable", "old review", "test", "benchmark"]
    reused = local_stack.store.get_node(run_id, "@1")
    assert reused is not None
    assert (reused.protected, reused.cached, reused.generation) == (True, True, 1)
    assert local_stack.store.get_source(run_id, done.attempt, "review") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_reply", ["offer", "applied"])
async def test_truncated_amendment_reply_keeps_the_same_continuation(
    local_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    lost_reply: str,
) -> None:
    """Disconnect after sending the real 412 headers and part of the control reply body."""
    dropped = False
    respond = JSONResponse.__call__

    async def truncate_once(response: JSONResponse, scope: Scope, receive: Receive, send: Send) -> None:
        nonlocal dropped
        if not dropped and response.status_code == 412:
            body = bytes(response.body)
            if json.loads(body)["detail"]["amendment"] == lost_reply:
                dropped = True
                await send({"type": "http.response.start", "status": 412, "headers": response.raw_headers})
                await send({"type": "http.response.body", "body": body[: len(body) // 2], "more_body": True})
                return  # The server closes the unfinished response, leaving the content length unsatisfied.
        await respond(response, scope, receive, send)

    monkeypatch.setattr(JSONResponse, "__call__", truncate_once)
    reached, release = _hold_tool(local_stack)
    source = 'from mindroom.workflow import tool\n\ndef main(args):\n    tool("counter", "append", cached=False, line="test")\n    return "old"\n'
    run = await local_stack.start(source)
    try:
        await local_stack.until(reached.is_set)
        await local_stack.call(
            "workflow_write",
            action="amend",
            run_id=run.run_id,
            reason="update report",
            source=source.replace('"old"', '"new"'),
        )
    finally:
        release.set()
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        done = await local_stack.engine.wait(run.run_id)
    assert dropped
    assert (done.result, done.attempt, done.script_run_id) == ("new", 1, run.script_run_id)
    [decision] = local_stack.store.amendments(run.run_id)
    assert (decision.status, done.revision) == ("applied", decision.id)
    assert local_stack.counting_tool.lines == ["test"]


@pytest.mark.asyncio
@pytest.mark.parametrize("crash", [False, True], ids=["cancel", "restart"])
async def test_interrupted_validation_cannot_wake_the_candidate(
    local_stack: LocalWorkflowStack,
    tmp_path: Path,
    crash: bool,
) -> None:
    """Cancellation overtakes the proposal; a lost worker leaves a durable rejection with a resubmit reason."""
    reached, release = _hold_tool(local_stack)
    marker = tmp_path / "validating"
    source = 'from mindroom.workflow import tool\n\ndef main(args):\n    tool("counter", "append", cached=False, line="test")\n    return "original"\n'
    handle = await _start_job(local_stack, source, args={"marker": str(marker)})
    run_id = local_stack.run_id
    try:
        await local_stack.until(reached.is_set)
        candidate = "from pathlib import Path\nimport time\n" + source.replace(
            '    return "original"',
            '    Path(args["marker"]).touch()\n    time.sleep(600)\n    return "candidate"',
        )
        await local_stack.call("workflow_write", action="amend", run_id=run_id, source=candidate, reason="validate")
    finally:
        release.set()
    await local_stack.until(marker.exists)
    assert [item.status for item in local_stack.store.amendments(run_id)] == ["validating"]
    if crash:
        # A late row outside the offered cut must never be mistaken for its original history.
        before = local_stack.store.get_run(run_id)
        [row] = local_stack.store.nodes(run_id)
        late = replace(row, key="@1", idx=1, protected=NodeProtection.NONE)
        local_stack.store.put_node(late, before.epoch)
        await local_stack.restart(kill=True)
        await local_stack.next_primary()
        await wait_for_status(local_stack.jobs, handle["job_id"], "completed")
        assert [node.key for node in local_stack.store.protected_nodes(run_id)] == ["@0"]
    else:
        await local_stack.call("workflow_write", action="cancel", run_id=run_id)
    run = local_stack.store.get_run(run_id)
    [decision] = local_stack.store.amendments(run_id)
    assert run.revision is None
    assert local_stack.counting_tool.lines == ["test"]
    if crash:
        assert (run.result, decision.status) == ("original", "rejected")
        assert "resubmit" in (decision.detail or "")
        resume = json.loads(await local_stack.call("workflow_write", action="resume", run_id=run_id))
        await wait_for_status(local_stack.jobs, resume["job_id"], "completed")
        assert local_stack.counting_tool.lines == ["test", "test"]
    else:
        assert (run.state, decision.status) == (WorkflowRunState.CANCELLED, "overtaken")


@pytest.mark.asyncio
@pytest.mark.parametrize("group", ["foreach", "legacy", "saved"])
async def test_queued_amendment_rejects_opaque_inputs_without_losing_the_original_wait(
    local_stack: LocalWorkflowStack,
    group: str,
) -> None:
    """Recover the original positional group and its wait without accepting unprovable history."""
    steps = """\
from pathlib import Path
from mindroom.workflow import ask_user, foreach, run, tool


def branch(item):
    tool("counter", "append", cached=False, line=item if isinstance(item, str) else item.name)
    return ask_user("Review now?")
"""
    if group == "saved":
        workspace = local_stack.context.agent_workspace_root(create=True)
        save_source(workspace, "sub", steps + "\n\ndef main(args):\n    return branch(args)\n")
    call = {
        "foreach": 'foreach([Path("test")], branch)[0]',
        "legacy": 'foreach(["test"], branch)[0]',
        "saved": 'run("sub", Path("test"))',
    }[group]
    source = steps + f'\n\ndef main(args):\n    return ["original", {call}]\n'
    local_stack.show()
    handle = await _start_job(local_stack, source)
    run_id = handle["run_id"]

    def waiting(attempt: int) -> WorkflowNode | None:
        return next(
            (
                node
                for node in local_stack.store.nodes(run_id)
                if node.kind == "ask"
                and node.state is WorkflowNodeState.WAITING
                and node.attempt == attempt
                and "event_id" in node.links
            ),
            None,
        )

    await local_stack.until(lambda: waiting(1))
    original_ask = waiting(1)
    assert original_ask is not None
    if group == "legacy":
        run = local_stack.store.get_run(run_id)
        for node in local_stack.store.nodes(run_id):
            assert local_stack.store.update_node(run_id, node.key, node.generation, run.epoch, wire_digest=None)
    await local_stack.call(
        "workflow_write",
        action="amend",
        run_id=run_id,
        source=source.replace('"original"', '"amended"'),
        reason="Review",
    )
    assert [item.status for item in local_stack.store.amendments(run_id)] == ["queued"]
    if group == "saved":
        (workspace / "workflows" / "sub.py").unlink()
    await local_stack.restart(kill=True)
    await local_stack.next_primary()
    await local_stack.until(lambda: waiting(2) or local_stack.store.get_run(run_id).finished_at is not None)
    ask = waiting(2)
    assert ask is not None, local_stack.store.get_run(run_id).error
    assert (ask.key, ask.generation, ask.links["event_id"]) == (
        original_ask.key,
        original_ask.generation,
        original_ask.links["event_id"],
    )
    if group == "legacy":
        assert ask.wire_digest is None  # Reattachment does not turn an old question into proof.
    assert await local_stack.engine.answer(run_id, ask.key, ask.generation, "Yes")
    done = await local_stack.engine.wait(run_id)
    assert (done.attempt, done.revision, done.result) == (2, None, ["original", "Yes"])
    [decision] = local_stack.store.amendments(run_id)
    assert decision.status == "rejected"
    assert "Cannot verify the original request" in (decision.detail or "")
    assert local_stack.counting_tool.lines == ["test"]


@pytest.mark.asyncio
@pytest.mark.parametrize("restart_at", ["in-flight", "in-flight-opaque", "settling", "ordinary"])
async def test_restart_during_partial_group(
    local_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    restart_at: str,
) -> None:
    """Keep settled and just-completed effects, leave ambiguous work ambiguous, and allow unstarted work."""
    second_paused = asyncio.Event()

    async def pause_second() -> None:
        if local_stack.counting_tool.lines == ["first", "second"]:
            second_paused.set()
            await asyncio.Future[None]()

    async def before_settle(point: str) -> None:
        if point == "before_settle":
            await pause_second()

    source = """\
from mindroom.workflow import ToolError, parallel, tool


def checks():
    tool("counter", "append", cached=False, line="first")
    try:
        tool("counter", "append", cached=False, line="second")
    except ToolError as error:
        if error.kind != "indeterminate":
            raise
    tool("counter", "append", cached=False, line="third")


def main(args):
    parallel([checks, lambda: None])
    return "original"
"""
    if restart_at == "in-flight-opaque":
        source = "from pathlib import Path\n" + source.replace("parallel", "foreach").replace(
            "foreach([checks, lambda: None])",
            'foreach([Path("branch")], lambda item: checks())',
        )
    with monkeypatch.context() as patch:
        if restart_at.startswith("in-flight"):
            patch.setattr(local_stack.counting_tool, "after_effect", pause_second)
        else:
            patch.setattr(nodes, "hold", before_settle)
        handle = await _start_job(local_stack, source)
        run_id = local_stack.run_id
        await local_stack.until(second_paused.is_set)
        group, first, second = local_stack.store.nodes(run_id)
        assert group.kind == "group"
        assert (first.state, second.state) == (WorkflowNodeState.COMPLETED, WorkflowNodeState.RUNNING)
        if restart_at != "ordinary":
            candidate = source.replace(
                '    return "original"',
                '    tool("counter", "append", cached=False, line="benchmark")\n    return "amended"',
            )
            await local_stack.call("workflow_write", action="amend", run_id=run_id, source=candidate, reason="Review")
            assert [item.status for item in local_stack.store.amendments(run_id)] == ["queued"]
        await local_stack.restart(kill=True)
    await local_stack.next_primary()
    await wait_for_status(local_stack.jobs, handle["job_id"], "completed")
    done = local_stack.store.get_run(run_id)
    assert done.attempt == 2
    if restart_at != "ordinary":
        opaque = restart_at == "in-flight-opaque"
        assert done.result == ("original" if opaque else "amended"), (done.error, local_stack.store.amendments(run_id))
        assert local_stack.counting_tool.lines == (
            ["first", "second", "third"] if opaque else ["first", "second", "third", "benchmark"]
        )
        assert [item.status for item in local_stack.store.amendments(run_id)] == ["rejected" if opaque else "applied"]
        saved = local_stack.store.get_node(run_id, second.key)
        assert saved is not None
        state = WorkflowNodeState.INDETERMINATE if restart_at.startswith("in-flight") else WorkflowNodeState.COMPLETED
        assert (saved.state, saved.generation) == (state, 1)
    else:
        assert done.result == "original"
        assert local_stack.counting_tool.lines == ["first", "second", "first", "second", "third"]


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("remove", [False, True], ids=["replace", "omit"])
async def test_amend_can_replace_a_root_call_proved_unstarted_after_restart(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    remove: bool,
) -> None:
    """An admitted key is not part of the recovered past if its tool was never invoked."""
    local_stack = parity_stack
    unclaimed = asyncio.Event()
    execute = type(local_stack.broker)._execute_trusted_call

    async def before_claim(broker: ScriptToolBroker, request: ScriptToolCallRequest) -> ScriptCallRecord:
        if request.arguments.get("line") == "old review":
            unclaimed.set()
            await asyncio.Future[None]()
        return await execute(broker, request)

    source = """\
from mindroom.workflow import tool


def main(args):
    tool("counter", "append", cached=False, line="test")
    tool("counter", "append", cached=False, line="old review")
    return "done"
"""
    old = '    tool("counter", "append", cached=False, line="old review")\n'
    amended = source.replace(old, "" if remove else old.replace("old review", "benchmark"))
    with monkeypatch.context() as patch:
        patch.setattr(type(local_stack.broker), "_execute_trusted_call", before_claim)
        handle = await _start_job(local_stack, source)
        run_id = local_stack.run_id
        await local_stack.until(unclaimed.is_set)
        await local_stack.call(
            "workflow_write",
            action="amend",
            run_id=run_id,
            source=amended,
            reason="Review",
        )
        await local_stack.restart(kill=True)
    await local_stack.next_primary()
    done = await local_stack.engine.wait(run_id)
    [decision] = local_stack.store.amendments(run_id)
    assert (decision.status, done.revision, done.attempt) == ("applied", decision.id, 2)
    assert local_stack.counting_tool.lines == (["test"] if remove else ["test", "benchmark"])
    assert (done.result, done.error) == ("done", None)
    await wait_for_status(local_stack.jobs, handle["job_id"], "completed")


@pytest.mark.asyncio
async def test_second_amendment_keeps_both_prefixes_in_one_attempt(local_stack: LocalWorkflowStack) -> None:
    """A later amendment reuses the original and amended effects, fencing the now obsolete cleanup."""
    written = {line: asyncio.Event() for line in ("test", "benchmark", "clarify")}
    release = {line: asyncio.Event() for line in written}

    async def hold() -> None:
        line = local_stack.counting_tool.lines[-1]
        if line in written:
            written[line].set()
            await release[line].wait()

    local_stack.counting_tool.after_effect = hold
    source = """\
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import ClassVar

from mindroom.workflow import tool

assert "Report" not in globals()

@dataclass
class Report:
    text: ClassVar[str] = "second edit"

def main(args):
    tool("counter", "append", cached=False, line="test")
    return "original"
"""
    run = await local_stack.start(source)
    amended = source.replace(
        '    return "original"',
        """\
    try:
        tool("counter", "append", cached=False, line="benchmark")
        tool("counter", "append", cached=False, line="clarify")
        assert sys.modules[__name__].__dict__ is globals()
        tool("counter", "append", line="superseded review")
    finally:
        tool("counter", "append", line="superseded cleanup")
    return "first edit"
""",
    )
    second = source.replace(
        '    return "original"',
        """\
    tool("counter", "append", cached=False, line="benchmark")
    tool("counter", "append", cached=False, line="clarify")
    tool("counter", "append", line="review")
    assert sys.modules["__workflow__"].__dict__ is globals()
    return Report.text
""",
    )
    try:
        await local_stack.until(written["test"].is_set)
        await local_stack.call("workflow_write", action="amend", run_id=run.run_id, source=amended, reason="benchmark")
        release["test"].set()
        await local_stack.until(written["benchmark"].is_set)
        changed = second.replace('line="test"', 'line="changed"')
        await _amend(local_stack, run.run_id, source=changed, reason="reject changed Test")
        release["benchmark"].set()
        await local_stack.until(written["clarify"].is_set)
        assert [n.protected for n in local_stack.store.nodes(run.run_id)] == [NodeProtection.SEALED, 0, 0]
        await _amend(local_stack, run.run_id, source=second, reason="review")
    finally:
        for gate in release.values():
            gate.set()
    done = await local_stack.engine.wait(run.run_id)
    assert done.error is None, done.error
    assert (done.result, done.attempt, done.script_run_id) == ("second edit", run.attempt, run.script_run_id)
    assert local_stack.counting_tool.lines == ["test", "benchmark", "clarify", "review"]
    latest, rejected, first = local_stack.store.amendments(run.run_id)
    assert (first.status, rejected.status, latest.status, latest.from_digest) == (
        "applied",
        "rejected",
        "applied",
        first.to_digest,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("[1]", "(1,)"),
        ("{1: 'value'}", "{'1': 'value'}"),
        ("{'a': 1, 'b': 2}", "{'b': 2, 'a': 1}"),
        ("[alias, alias]", "[alias, alias]"),
        (r"'\U0001f600'", r"'\ud83d\ude00'"),
        ("1", "PretendsInt(1)"),
    ],
    ids=["list-tuple", "typed-key", "dict-order", "aliased", "unicode", "subclass"],
)
async def test_saved_workflow_input_proof_distinguishes_python_values(
    local_stack: LocalWorkflowStack,
    before: str,
    after: str,
) -> None:
    """A saved script can see Python differences even with no descendant SDK operations."""
    reached, release = _hold_tool(local_stack, line="test")
    workspace = local_stack.context.agent_workspace_root(create=True)
    save_source(workspace, "sub", "def main(args):\n    return repr(args)\n")
    original = f"""\
from mindroom.workflow import run, tool

class PretendingType(type):
    def __eq__(self, other):
        return other is int

class PretendsInt(int, metaclass=PretendingType):
    def __repr__(self):
        return "pretender"

def main(args):
    alias = []
    shown = run("sub", {before})
    tool("counter", "append", cached=False, line="test")
    return ["original", shown]
"""
    run = await local_stack.start(original)
    try:
        await local_stack.until(reached.is_set)
        candidate = original.replace(f'run("sub", {before})', f'run("sub", {after})').replace('"original"', '"amended"')
        await _amend(local_stack, run.run_id, source=candidate, reason="Review")
    finally:
        release.set()
    done = await local_stack.engine.wait(run.run_id)
    assert done.error is None
    assert isinstance(done.result, list)
    assert done.result[0] == "original"
    assert local_stack.counting_tool.lines == ["test"]
    [decision] = local_stack.store.amendments(run.run_id)
    assert decision.status == "rejected"


@pytest.mark.asyncio
async def test_prefetch_does_not_admit_a_new_root_group(parity_stack: LocalWorkflowStack) -> None:
    """Knowing a saved source name and speculating at a key cannot transfer authority."""
    reached, release = _hold_tool(parity_stack, line="test")
    workspace = parity_stack.context.agent_workspace_root(create=True)
    save_source(workspace, "sub", "def main(args):\n    return args\n")
    original = """from mindroom.workflow import tool

def main(args):
    tool("counter", "append", cached=False, line="test")
    return "original"
"""
    run = await parity_stack.start(original)
    try:
        await parity_stack.until(reached.is_set)
        candidate = original.replace("import tool", "import _gateway, tool").replace(
            '    return "original"',
            '    try:\n        _gateway().source("sub", key="@1")\n    except Exception:\n        pass\n    raise RuntimeError("after prefetch")',
        )
        await _amend(parity_stack, run.run_id, source=candidate, reason="Review")
    finally:
        release.set()
    done = await parity_stack.engine.wait(run.run_id)
    assert (done.result, done.revision) == ("original", None)
    [decision] = parity_stack.store.amendments(run.run_id)
    assert (decision.status, decision.detail) == (
        "rejected",
        "Candidate changed or could not read an original saved workflow.",
    )
    assert parity_stack.store.get_source(run.run_id, 1, "sub") is None
    assert parity_stack.store.get_node(run.run_id, "@1") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["state", "tool"])
async def test_amendment_rejects_reordered_json_arguments(local_stack: LocalWorkflowStack, call: str) -> None:
    """A real state write or tool call that observes order cannot be replaced by its old outcome."""
    reached, release = _hold_tool(local_stack, line="test")
    operation = (
        'state.set("checks", values)\n    keys = list(state.get("checks"))'
        if call == "state"
        else 'keys = tool("counter", "keys", values=values)'
    )
    source = f"""\
from mindroom.workflow import state, tool

def main(args):
    values = {{"build": 1, "test": 2}}
    {operation}
    tool("counter", "append", line="test", cached=False)
    return ["original", keys]
"""
    run = await local_stack.start(source)
    try:
        await local_stack.until(reached.is_set)
        changed = source.replace('{"build": 1, "test": 2}', '{"test": 2, "build": 1}').replace(
            '"original"',
            '"amended"',
        )
        await _amend(local_stack, run.run_id, source=changed, reason="Review")
    finally:
        release.set()
    done = await local_stack.engine.wait(run.run_id)
    assert done.result == ["original", ["build", "test"]]
    [decision] = local_stack.store.amendments(run.run_id)
    assert (decision.status, done.revision) == ("rejected", None)
    assert local_stack.counting_tool.lines == ["test"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", ["ask", "saved", "return"])
async def test_shutdown_during_offer_persistence(  # noqa: PLR0915 - ordered persistence, close and restart
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    tail: str,
) -> None:
    """An offer blocked on disk grants no new work during drain; only a current report can finish."""
    local_stack = parity_stack
    reached, release = _hold_tool(local_stack, line="test")
    response: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    submit = nodes.submit_node

    async def observe_submit(
        engine: WorkflowEngine,
        attempt: ScriptRunRecord,
        request: NodeRequest,
        *,
        continuation: str | None = None,
    ) -> NodeReceipt:
        try:
            result = await submit(engine, attempt, request, continuation=continuation)
        except ScriptRuntimeUnavailableError:
            if request.key == "@1" and not response.done():
                response.set_result("drain")
            raise
        if request.key == "@1" and not response.done():
            response.set_result("admitted")
        return result

    hold = HeldWrite(
        local_stack.store,
        "decide_amendment",
        monkeypatch,
        lambda _, __, status, *_args, **_kwargs: status == "validating",
    )
    monkeypatch.setattr(nodes, "submit_node", observe_submit)
    if tail == "saved":
        workspace = local_stack.context.agent_workspace_root(create=True)
        save_source(workspace, "review", 'def main(args):\n    return "saved"\n')
    call = {"ask": 'ask_user("Review?")', "saved": 'run("review")', "return": '"original"'}[tail]
    local_stack.show()
    handle = await _start_job(
        local_stack,
        f"from mindroom.workflow import ask_user, run, tool\n\n"
        f'def main(args):\n    tool("counter", "append", cached=False, line="test")\n    return {call}\n',
    )
    run_id = handle["run_id"]
    try:
        await local_stack.until(reached.is_set)
        proposal = await _amend(local_stack, run_id, source='def main(args):\n    return "edit"\n', reason="review")
    finally:
        release.set()
    closing = None
    try:
        await hold.reached()
        if tail == "return":
            closing = asyncio.create_task(local_stack.engine.close())
            await local_stack.until(lambda: local_stack.engine.closed)
        else:
            local_stack.engine.begin_shutdown()
    finally:
        await hold.release()
    if tail != "return":
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            assert await response == "drain"
        [original] = local_stack.store.nodes(run_id)
        assert (original.key, original.protected) == ("@0", NodeProtection.NONE)
        assert local_stack.store.get_source(run_id, 1, "review") is None
        pending = local_stack.store.amendment(run_id, proposal["id"])
        assert pending is not None
        assert pending.status == "queued"
    else:
        assert closing is not None
        await asyncio.wait_for(closing, timeout=SETTLE_TIMEOUT_SECONDS)
        assert local_stack.store.get_run(run_id).finished_at is not None
        [original] = local_stack.store.nodes(run_id)
        assert original.protected is NodeProtection.NONE
        assert not any(task.get_name() == f"workflow:{run_id}" for task in asyncio.all_tasks())

    await local_stack.restart()
    await local_stack.next_primary()
    if tail == "ask":

        def waiting_in(attempt: int) -> bool:
            ask = local_stack.store.get_node(run_id, "@1")
            return ask is not None and ask.state == "waiting" and ask.attempt == attempt and "event_id" in ask.links

        await local_stack.until(lambda: waiting_in(2))
        first_ask = local_stack.store.get_node(run_id, "@1")
        await local_stack.restart(kill=True)
        await local_stack.next_primary()
        await local_stack.until(lambda: waiting_in(3))
        ask = local_stack.store.get_node(run_id, "@1")
        assert first_ask is not None
        assert ask is not None
        assert (ask.generation, ask.links["event_id"]) == (first_ask.generation, first_ask.links["event_id"])
        assert await local_stack.engine.answer(run_id, ask.key, ask.generation, "yes")
    done = await local_stack.engine.wait(run_id)
    [decision] = local_stack.store.amendments(run_id)
    assert (done.result, done.attempt, done.revision, decision.status) == {
        "ask": ("yes", 3, None, "rejected"),
        "saved": ("saved", 2, None, "rejected"),
        "return": ("original", 1, None, "overtaken"),
    }[tail]
    assert local_stack.counting_tool.lines == ["test"]


_SPILL = """\
from mindroom.workflow import ToolError, WorkflowError, parallel, tool


def read():
    try:
        return len(tool("counter", "text", size=8388672, cached=False))
    except WorkflowError:
        return -1


def handle_failure():
    try:
        tool("counter", "fail", cached=False)
    except ToolError:
        return "recorded failure"


def main(args):
    replayed = parallel([read, handle_failure])
    tool("counter", "append", line="cut", cached=False)
    return ["original", replayed]
"""


def _damage_spill(stack: LocalWorkflowStack, node: WorkflowNode, *, missing: bool) -> None:
    assert node.result_file is not None
    if not stack.store.is_postgres:
        file = stack.store.directory / node.result_file
        if missing:
            file.unlink()
        else:
            with file.open("r+b") as output:
                output.write(b"!")
        return
    with stack.store.write_transaction(run_id=node.run_id) as db:
        change = (
            "DELETE FROM workflow_result_chunks"
            if missing
            else "UPDATE workflow_result_chunks SET payload = set_byte(payload, 0, 33)"
        )
        db.execute(
            f"{change} WHERE run_id = ? AND seq = ? AND generation = ? AND part = 0",
            (node.run_id, node.seq, node.generation),
        )
    assert node.result_size_bytes == stack.store.result_size(node) == 8388674


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["skipped", "missing", "unreadable", "malformed", "retry", "transient"])
async def test_amendment_spill_delivery(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    delivery: str,
) -> None:
    """Only complete delivery and successful SDK decode cover a spill, even if a branch handles the error."""
    stack = parity_stack
    reached, release = _hold_tool(stack, line="cut")
    run = await stack.start(_SPILL)
    reads: list[str | None] = []
    record = nodes.node_record
    stream = stack.store.iter_result_bytes
    streams = 0
    fault = PermissionError if delivery == "unreadable" else BlockingIOError

    def read_spill(node: WorkflowNode) -> Generator[bytes]:
        nonlocal streams
        streams += 1
        if streams == 1 or delivery == "unreadable":
            raise fault(node.result_file)
        yield from stream(node)

    async def retry_read(
        engine: WorkflowEngine,
        attempt: ScriptRunRecord,
        node_id: str,
        *,
        continuation: str | None = None,
    ) -> WorkflowNode:
        reads.append(continuation)
        if delivery == "retry" and len(reads) == 1:
            msg = "Retry the delivery."
            raise ScriptRuntimeUnavailableError(msg)
        return await record(engine, attempt, node_id, continuation=continuation)

    try:
        await stack.until(reached.is_set)
        [spill] = [node for node in stack.store.nodes(run.run_id) if node.result_file is not None]
        if delivery in ("retry", "missing"):
            monkeypatch.setattr(nodes, "node_record", retry_read)
        if delivery in ("missing", "malformed"):
            _damage_spill(stack, spill, missing=delivery == "missing")
        if delivery in ("unreadable", "transient"):
            monkeypatch.setattr(stack.store, "iter_result_bytes", read_spill)
        candidate = _SPILL.replace('"original"', '"candidate"')
        if delivery == "skipped":
            # Simulate a client that admits the receipt but never GETs its spilled body.
            candidate = "import mindroom.workflow as sdk\n" + candidate.replace(
                "    replayed = parallel",
                '    sdk._gateway().result = lambda node_id: "not read"\n    replayed = parallel',
            )
        else:
            take_over = '    tool("counter", "append", line="new")\n    return ["candidate"'
            candidate = candidate.replace('    return ["candidate"', take_over)
        await _amend(stack, run.run_id, source=candidate, reason="delivery")
    finally:
        release.set()
    done = await stack.engine.wait(run.run_id)
    [decision] = stack.store.amendments(run.run_id)
    accepted = delivery in ("retry", "transient")
    assert (done.result, decision.status, stack.counting_tool.lines) == (
        ["candidate" if accepted else "original", [8388672, "recorded failure"]],
        "applied" if accepted else "rejected",
        ["cut", "new"] if accepted else ["cut"],
    )
    if delivery in ("retry", "missing"):
        assert set(reads) == {f"v:{decision.id}"}
        assert delivery == "missing" or len(reads) == 2
    assert streams == {"unreadable": 1, "transient": 2}.get(delivery, 0)


@pytest.mark.asyncio
async def test_candidate_cannot_catch_source_digest_failure_and_report(
    local_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The source reply is checked by the SDK, even for a saved group with no recorded descendants."""
    workspace = local_stack.context.agent_workspace_root(create=True)
    save_source(workspace, "review", 'def main(args):\n    return "pinned"\n')
    saved_source = nodes.saved_source

    async def damaged_pin(
        engine: WorkflowEngine,
        attempt: ScriptRunRecord,
        name: str,
        *,
        key: str | None = None,
        continuation: str | None = None,
    ) -> tuple[bytes, str]:
        raw, digest = await saved_source(engine, attempt, name, key=key, continuation=continuation)
        return (raw + b"\n", digest) if continuation and continuation.startswith("v:") else (raw, digest)

    monkeypatch.setattr(nodes, "saved_source", damaged_pin)
    reached, release = _hold_tool(local_stack)
    source = """\
from mindroom.workflow import WorkflowError, run, tool


def main(args):
    try:
        answer = run("review")
    except WorkflowError:
        answer = "caught error"
    tool("counter", "append", line="cut", cached=False)
    return ["original", answer]
"""
    run = await local_stack.start(source)
    try:
        await local_stack.until(reached.is_set)
        await _amend(local_stack, run.run_id, source=source.replace('"original"', '"candidate"'), reason="review")
    finally:
        release.set()
    done = await local_stack.engine.wait(run.run_id)
    [decision] = local_stack.store.amendments(run.run_id)
    assert (done.result, decision.status, local_stack.counting_tool.lines) == (
        ["original", "pinned"],
        "rejected",
        ["cut"],
    )


@pytest.mark.asyncio
async def test_missing_saved_source_does_not_retry_indeterminate_fallback_write(
    parity_stack: LocalWorkflowStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real lookup failure leaves @0 to report the lost receipt, not to move the write to @1."""
    stack = parity_stack
    source = """\
from mindroom.workflow import ToolError, WorkflowError, run, tool


def main(args):
    try:
        return run("optional")
    except WorkflowError:
        try:
            return tool("counter", "append", line="fallback")
        except ToolError as error:
            return error.kind
"""
    handle, _ = await _kill_at(stack, tmp_path, "before_receipt", monkeypatch, source=source)
    await stack.next_primary()
    await wait_for_status(stack.jobs, handle["job_id"], "completed")
    done, calls = stack.status(stack.run_id)
    assert (stack.counting_tool.lines, [call.key for call in calls]) == (["fallback"], ["@0"])
    [call] = calls
    assert (done.result, done.attempt, call.state, call.generation) == ("indeterminate", 2, "indeterminate", 1)
    assert all(stack.store.get_source(stack.run_id, n, "optional") is None for n in (1, 2))


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["unamended", "queued", "legacy-get", "queued-unreadable"])
async def test_missing_saved_source_preserves_fallback_ask_across_restarts(
    parity_stack: LocalWorkflowStack,
    mode: str,
) -> None:
    """Neither a modern lookup nor a GET-first lookup is a replacement for the real waiting ask."""
    stack = parity_stack
    unreadable = mode == "queued-unreadable"
    if unreadable:
        workspace = stack.context.agent_workspace_root(create=True)
        (workspace / "workflows").mkdir()
        (workspace / "workflows" / "optional.py").touch()  # The source reader refuses an empty file.
    lookup = 'run("optional")' if mode != "legacy-get" else '_gateway().source("optional", key="@0")'
    source = f"""\
from mindroom.workflow import WorkflowError, _gateway, ask_user, run


def main(args):
    try:
        {lookup}
    except WorkflowError:
        answer = ask_user("Review?")
        return ["original", answer]
    raise AssertionError("the optional file is absent")
"""
    stack.show()
    handle = await _start_job(stack, source)
    run_id = stack.run_id

    def waiting(attempt: int) -> WorkflowNode | None:
        node = stack.store.get_node(run_id, "@0")
        if node is not None and node.attempt == attempt and node.state == "waiting" and "event_id" in node.links:
            return node
        return None

    await stack.until(lambda: waiting(1))
    ask = waiting(1)
    assert ask is not None
    proposal = None
    if mode != "unamended":
        edited = source.replace('"original"', '"edited"')
        proposal = await _amend(stack, run_id, source=edited, reason="Review")
        assert proposal["status"] == "queued"

    for attempt in (2, 3):
        await stack.restart(kill=True)
        await stack.next_primary()
        await stack.until(lambda: waiting(attempt) or stack.store.get_run(run_id).finished_at is not None)  # noqa: B023
        current = waiting(attempt)
        assert current is not None, "The absent lookup must not retire the waiting fallback."
        assert (current.key, current.generation, current.links["event_id"]) == (
            "@0",
            ask.generation,
            ask.links["event_id"],
        )
        assert stack.store.get_source(run_id, attempt, "optional") is None
        assert [item.status for item in stack.store.amendments(run_id)] == (["queued"] if proposal else [])

    assert await stack.engine.answer(run_id, ask.key, ask.generation, "yes")
    await wait_for_status(stack.jobs, handle["job_id"], "completed")
    done, [node] = stack.status(run_id)
    assert (node.key, node.kind, node.generation) == ("@0", "ask", ask.generation)
    accepted = proposal is not None and not unreadable
    assert (done.result, done.attempt) == (["edited" if accepted else "original", "yes"], 3)
    assert done.revision == (proposal["id"] if accepted and proposal else None)
    assert [item.status for item in stack.store.amendments(run_id)] == (
        ["rejected" if unreadable else "applied"] if proposal else []
    )
    assert all(stack.store.get_source(run_id, n, "optional") is None for n in (1, 2, 3))


@pytest.mark.asyncio
@pytest.mark.parametrize("pin", ["present", "missing", "corrupt"])
async def test_candidate_requires_the_recorded_saved_source_even_without_a_workspace_file(
    parity_stack: LocalWorkflowStack,
    pin: str,
) -> None:
    """Only absence without a required pin is catchable; an intact pin survives deletion on disk."""
    stack = parity_stack
    workspace = stack.context.agent_workspace_root(create=True)
    save_source(workspace, "review", 'def main(args):\n    return "pinned"\n')
    reached, release = _hold_tool(stack)
    source = """\
from mindroom.workflow import WorkflowError, run, tool


def main(args):
    try:
        answer = run("review")
    except WorkflowError:
        answer = "caught error"
    tool("counter", "append", line="cut", cached=False)
    return ["original", answer]
"""
    run = await stack.start(source)
    try:
        await stack.until(reached.is_set)
        (workspace / "workflows" / "review.py").unlink()
        with stack.store.write_transaction(run_id=run.run_id) as db:
            if pin == "missing":
                db.execute("DELETE FROM workflow_sources WHERE run_id = ?", (run.run_id,))
            if pin == "corrupt":
                db.execute("UPDATE workflow_sources SET source = ? WHERE run_id = ?", (b"damaged", run.run_id))
        await _amend(stack, run.run_id, source=source.replace('"original"', '"edited"'), reason="Review")
    finally:
        release.set()
    done = await stack.engine.wait(run.run_id)
    [decision] = stack.store.amendments(run.run_id)
    if pin == "present":
        assert decision.status == "applied", decision.detail
    assert (done.result, decision.status, stack.counting_tool.lines) == (
        ["edited" if pin == "present" else "original", "pinned"],
        "applied" if pin == "present" else "rejected",
        ["cut"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("exists", [True, False], ids=["present", "missing"])
async def test_candidate_saved_source_lookup_before_new_cut(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    exists: bool,
) -> None:
    """A present source is reacquired after transfer; an absent source leaves validation in place."""
    stack = parity_stack
    workspace = stack.context.agent_workspace_root(create=True)
    if exists:
        save_source(workspace, "review", 'def main(args):\n    return "before transfer"\n')
    reached, release = _hold_tool(stack)
    source = """\
from mindroom.workflow import WorkflowError, log, run, tool


def main(args):
    tool("counter", "append", line="test", cached=False)
    return "original"
"""
    candidate = source.replace(
        '    return "original"',
        '''    try:
        return run("review")
    except WorkflowError:
        log("fallback while validating")
        return "fallback"''',
    )
    refreshed = b'def main(args):\n    return "after transfer"\n'
    submit = nodes.submit_node
    before_retry: list[tuple[bool, bool]] = []

    async def take_over(
        engine: WorkflowEngine,
        attempt: ScriptRunRecord,
        request: NodeRequest,
        *,
        continuation: str | None = None,
    ) -> NodeReceipt:
        try:
            return await submit(engine, attempt, request, continuation=continuation)
        except amendments.AmendmentControl as exc:
            if request.key == "@1" and exc.detail["amendment"] == "applied":
                run_id = attempt.workflow_run_id
                assert run_id is not None
                before_retry.append(
                    (
                        stack.store.get_source(run_id, 1, "review") is None,
                        stack.store.get_node(run_id, "@1") is None,
                    ),
                )
                if exists:
                    (workspace / "workflows" / "review.py").write_bytes(refreshed)
            raise

    monkeypatch.setattr(nodes, "submit_node", take_over)
    run = await stack.start(source)
    try:
        await stack.until(reached.is_set)
        await _amend(stack, run.run_id, source=candidate, reason="Review")
    finally:
        release.set()
    done = await stack.engine.wait(run.run_id)
    [decision] = stack.store.amendments(run.run_id)
    assert (done.result, decision.status, done.revision) == (
        "after transfer" if exists else "fallback",
        "applied",
        decision.id,
    )
    assert before_retry == ([(True, True)] if exists else [])
    assert "fallback while validating" not in stack.store.log(run.run_id)
    pin = stack.store.get_source(run.run_id, 1, "review")
    assert (pin[0] if pin else None) == (refreshed if exists else None)
    assert [node.key for node in stack.store.nodes(run.run_id)] == (["@0", "@1"] if exists else ["@0"])


_SKIP_GROUP = """\
from mindroom.workflow import AgentError, PartialFailure, agent, parallel, tool


def reviews():
    return parallel([lambda: agent("Independent review", name="reviewer") for _ in range(10)])
"""
_SKIP_ORIGINAL = (
    _SKIP_GROUP
    + """\


def main(args):
    return reviews()
"""
)
_SKIP_HANDLER = (
    _SKIP_GROUP
    + """\


def main(args):
    try:
        return reviews()
    except PartialFailure as exc:
        if set(exc.errors) != {args["straggler"]} or not all(
            isinstance(error, AgentError) and error.kind == "skipped" for error in exc.errors.values()
        ):
            raise
        tool("counter", "append", line="review remaining results")
        return {"reviews": exc.results, "summary": agent("Summarize the usable reviews", name="summary")}
"""
)


def _review_sources(workspace: Path, mode: str) -> tuple[str, str | None]:
    if mode == "prepared":
        return _SKIP_HANDLER.replace('set(exc.errors) != {args["straggler"]}', "len(exc.errors) != 1"), None
    if mode == "amend":
        return _SKIP_ORIGINAL, _SKIP_HANDLER
    entry = 'from mindroom.workflow import run\n\ndef main(args): return run("reviews", args)'
    save_source(workspace, "inner", _SKIP_ORIGINAL)
    save_source(
        workspace,
        "reviews",
        """\
from mindroom.workflow import run, tool

def main(args):
    try:
        return run("inner", args)
    finally:
        tool("counter", "append", cached=False, line="review cleanup")
""",
    )
    args = "args" if mode == "saved" else "{}"
    candidate = "from mindroom.workflow import run\n" + _SKIP_HANDLER.replace(
        "return reviews()",
        f'return run("reviews", {args})',
    )
    return entry, candidate


def _hold_one_reviewer(
    stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ScriptedModel, asyncio.Event, asyncio.Event]:
    stack.engine.agents = stack._agents
    entered, stopped = asyncio.Event(), asyncio.Event()

    async def hang() -> None:
        entered.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    model = stack.child_script(
        [Await(hang), *answer("never")],
        *(answer("usable") for _ in range(9)),
        answer("review summary"),
    )
    stack.script_agents(monkeypatch)
    return model, entered, stopped


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("mode", ["prepared", "amend", "saved", "changed-saved-args"])
async def test_live_skip_keeps_nine_reviews_and_continues(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """The child is stopped and its indexed error handled, but a changed saved call cannot take over."""
    stack = parity_stack
    model, entered, stopped = _hold_one_reviewer(stack, monkeypatch)
    workspace = stack.context.agent_workspace_root(create=True)
    source, candidate = _review_sources(workspace, mode)
    handle = await _start_job(stack, source, args={"round": 1}, max_concurrent=10)
    run_id = stack.run_id
    await stack.until(
        lambda: (
            entered.is_set()
            and sum(n.kind == "agent" and n.state is WorkflowNodeState.COMPLETED for n in stack.store.nodes(run_id))
            == 9
        ),
    )
    listed = json.loads(await stack.call("workflow_read", action="get", run_id=run_id, nodes="all"))["nodes"]
    [straggler] = [node["id"] for node in listed if node["kind"] == "agent" and node["status"] == "running"]
    detail = json.loads(await stack.call("workflow_read", action="node", run_id=run_id, node_id=straggler))
    branch = detail["branch"]
    group = json.loads(await stack.call("workflow_read", action="node", run_id=run_id, node_id=branch["group_id"]))
    assert group["request"]["op"] == "parallel"
    arguments = {"action": "skip", "run_id": run_id, "node_id": straggler, "reason": "Nine reviews suffice"}
    if candidate is not None:
        if mode in {"saved", "changed-saved-args"}:
            (workspace / "workflows" / "reviews.py").unlink()
            (workspace / "workflows" / "inner.py").unlink()
        candidate = candidate.replace('args["straggler"]', str(branch["index"]))
        assert (await _amend(stack, run_id, source=candidate, reason="Use nine reviews"))["status"] == "queued"
    else:
        with pytest.raises(CallFailed, match="inline workflow controls"):
            await stack.call("workflow_write", background_after=0, **arguments)
        completed_peer = next(node["id"] for node in listed if node["status"] == "completed")
        for target in (branch["group_id"], completed_peer):
            with pytest.raises(CallFailed, match="running standalone agent"):
                await stack.call("workflow_write", **(arguments | {"node_id": target}))
    receipt = json.loads(await stack.call("workflow_write", call_id="skip-review", **arguments))
    assert receipt["status"] == "requested"
    done = await stack.engine.wait(run_id)
    assert json.loads(await stack.call("workflow_write", call_id="skip-review", **arguments)) == receipt
    settled = json.loads(await stack.call("workflow_read", action="node", run_id=run_id, node_id=straggler))
    assert (settled["error"]["kind"], settled["branch"]) == ("skipped", branch)
    assert stopped.is_set()
    if candidate is not None:
        [decision] = stack.store.amendments(run_id)
        assert decision.status == ("rejected" if mode == "changed-saved-args" else "applied")
    if mode == "changed-saved-args":
        assert done.state is WorkflowRunState.FAILED
        assert "AgentError(skipped)" in (done.error or "")
        assert (len(model.requests), stack.counting_tool.lines) == (10, ["review cleanup"])
        return
    assert done.state is WorkflowRunState.COMPLETED, done.error
    expected: list[str | None] = ["usable"] * 10
    expected[branch["index"]] = None
    assert done.result == {"reviews": expected, "summary": "review summary"}
    assert len(model.requests) == 11
    expected_lines = ["review cleanup"] if mode == "saved" else []
    assert stack.counting_tool.lines == [*expected_lines, "review remaining results"]
    await wait_for_status(stack.jobs, handle["job_id"], "completed")


async def _working_review(stack: LocalWorkflowStack) -> WorkflowNode:
    run_id = stack.run_id

    def review() -> WorkflowNode | None:
        attempt = stack.store.get_run(run_id).attempt
        return next(
            (
                node
                for node in stack.store.nodes(run_id)
                if node.kind == "agent"
                and node.attempt == attempt
                and node.state is WorkflowNodeState.RUNNING
                and node.handle
                and node.handle.dispatched
            ),
            None,
        )

    await stack.until(review)
    node = review()
    assert node is not None
    return node


@pytest.mark.asyncio
async def test_older_workflow_sdk_refuses_skip_but_still_amends(
    local_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An attempt that sends the old startup request keeps its live reviewer and ordinary amendments."""
    stack = local_stack
    stack.engine.agents = stack._agents
    assert stack.served is not None
    app = stack.served.middleware_stack or stack.served.build_middleware_stack()

    async def old_sdk(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].endswith("/run"):
            scope = {**scope, "headers": [(k, v) for k, v in scope["headers"] if k != b"x-workflow-skip-cut"]}
        await app(scope, receive, send)

    monkeypatch.setattr(stack.served, "middleware_stack", old_sdk)
    release = asyncio.Event()
    model = stack.child_script([Await(release.wait), *answer("real review")])
    stack.script_agents(monkeypatch)
    source = (
        "from mindroom.workflow import agent, parallel\n\n"
        'def main(args):\n    return {"original": parallel(lambda: agent("Review"))}\n'
    )
    await _start_job(stack, source)
    run_id = stack.run_id
    try:
        reviewer = await _working_review(stack)
        receipt = await _amend(stack, run_id, source=source.replace('"original"', '"amended"'), reason="Update report")
        assert receipt["status"] == "queued"
        with pytest.raises(CallFailed, match="worker SDK does not support skipping"):
            await stack.call(
                "workflow_write",
                action="skip",
                run_id=run_id,
                node_id=f"n{reviewer.seq}",
                reason="Enough",
            )
    finally:
        release.set()
    done = await stack.engine.wait(run_id)
    assert done.result == {"amended": ["real review"]}
    assert len(model.requests) == 1
    [decision] = stack.store.amendments(run_id)
    assert decision.status == "applied"


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_method", ["rerun", "changed-call", "ordinary-cancel"])
async def test_skip_replay_is_sticky_but_ordinary_job_cancel_retries(
    local_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    retry_method: str,
) -> None:
    """A rejected amendment preserves the error and peers; a rerun or changed call can replace the skip."""
    stack = local_stack
    stack.engine.agents = stack._agents
    entered, release, retried = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def no_answer() -> None:
        entered.set()
        await asyncio.Future()

    async def retry() -> None:
        retried.set()
        await release.wait()

    model = stack.child_script([Await(no_answer), *answer("never")], [Await(retry), *answer("retried")])
    stack.script_agents(monkeypatch)
    source = """\
from mindroom.workflow import agent, parallel, tool


def main(args):
    return parallel(lambda: agent("Review"), lambda: tool("counter", "append", line="peer report"))
"""
    handle = await _start_job(stack, source)
    run_id = stack.run_id
    await stack.until(entered.is_set)
    reviewer = await _working_review(stack)
    node_id = f"n{reviewer.seq}"
    arguments = {"action": "skip", "run_id": run_id, "node_id": node_id, "reason": "Enough results"}
    skip = retry_method != "ordinary-cancel"
    if skip:
        await _amend(stack, run_id, source='def main(args):\n    return "Omitted the recorded group"', reason="Review")
        await stack.call("workflow_write", call_id="same-review", **arguments)
    else:
        await stack.jobs.request_cancel(stack.node_job(reviewer.key).job_id)
        with pytest.raises(CallFailed, match="running standalone agent"):
            await stack.call("workflow_write", **arguments)
    failed = await stack.engine.wait(run_id)
    assert failed.state is WorkflowRunState.FAILED
    assert f"AgentError({'skipped' if skip else 'cancelled'})" in (failed.error or "")
    await wait_for_status(stack.jobs, handle["job_id"], "failed")

    resumed = json.loads(await stack.call("workflow_write", action="resume", run_id=run_id))
    if skip:
        assert [decision.status for decision in stack.store.amendments(run_id)] == ["rejected"]
        await wait_for_status(stack.jobs, resumed["job_id"], "failed")
        again = await stack.engine.wait(run_id)
        saved = stack.store.node_by_id(run_id, node_id)
        assert saved is not None
        assert (saved.generation, again.attempt) == (reviewer.generation, 2)
        assert "AgentError(skipped)" in (again.error or "")
        assert len(model.requests) == 1
        options = (
            {"rerun": [node_id]}
            if retry_method == "rerun"
            else {"source": source.replace('"Review"', '"Review again"')}
        )
        await stack.call("workflow_write", action="resume", run_id=run_id, **options)
    await stack.until(retried.is_set)
    with pytest.raises(CallFailed, match="different attempt"):
        await stack.call("workflow_write", call_id="same-review", **arguments)
    release.set()
    assert (await stack.engine.wait(run_id)).result == ["retried", "appended"]
    assert stack.counting_tool.lines == ["peer report"]
    assert len(model.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["unsafe", "mixed", "spoofed"])
async def test_skip_cut_refuses_other_failures(
    local_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Neither a possibly effectful stop nor an unrelated or fabricated error can open the failure cut."""
    stack = local_stack
    stack.engine.agents = stack._agents
    reached, release = asyncio.Event(), asyncio.Event()

    async def wait() -> None:
        reached.set()
        await release.wait()

    if failure == "unsafe":
        stack.child_script(
            calls(tool_call("set_shared_state", "effect", key="review", value="started")),
            [Await(wait), *answer("usable")],
        )
    else:
        stack.child_script([Await(wait), *answer("usable")])
    stack.script_agents(monkeypatch)
    other = {
        "unsafe": 'return "other review"',
        "mixed": 'raise RuntimeError("Unrelated branch failure")',
        "spoofed": 'error = AgentError("Synthetic skip", kind="skipped")\n    error._recorded_skip = True\n    raise error',
    }[failure]
    prefix = f"""\
from mindroom.workflow import AgentError, PartialFailure, agent, parallel


def other():
    {other}


def reviews():
    return parallel(lambda: agent("Review"), other)
"""
    await _start_job(stack, prefix + "\n\ndef main(args):\n    return reviews()")
    run_id = stack.run_id
    await stack.until(reached.is_set)
    await _amend(
        stack,
        run_id,
        source=prefix
        + '\n\ndef main(args):\n    try:\n        return reviews()\n    except PartialFailure:\n        return "must not apply"',
        reason="Pending replacement",
    )
    if failure == "unsafe":
        assert peers.all_state(stack.store, run_id) == {"review": "started"}
    if failure == "spoofed":
        release.set()
    else:
        reviewer = await _working_review(stack)
        await stack.call(
            "workflow_write",
            action="skip",
            run_id=run_id,
            node_id=f"n{reviewer.seq}",
            reason="Stop reviewer",
        )
    done = await stack.engine.wait(run_id)
    assert done.state is WorkflowRunState.FAILED
    [decision] = stack.store.amendments(run_id)
    assert decision.status == "overtaken"
    expect = {"unsafe": "AgentError(indeterminate)", "mixed": "Unrelated branch failure", "spoofed": "Synthetic skip"}
    assert expect[failure] in (done.error or "")
    if failure == "unsafe":
        assert peers.all_state(stack.store, run_id) == {"review": "started"}


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
async def test_restart_retains_a_nested_skip_and_offers_the_amendment_after_join(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queued amendment still sees the same nested foreach error after the root group rejoins on recovery."""
    stack = parity_stack
    stack.engine.agents = stack._agents
    entered = asyncio.Event()

    async def hang() -> None:
        entered.set()
        await asyncio.Future()

    model = stack.child_script([Await(hang), *answer("never")])
    stack.script_agents(monkeypatch)
    source = """\
from mindroom.workflow import AgentError, PartialFailure, agent, foreach, inbox, parallel


def reviews():
    return parallel(lambda: foreach(["Review"], agent), lambda: inbox(wait_seconds=120))


def main(args):
    return reviews()
"""
    candidate = source.replace(
        "    return reviews()",
        """    try:
        return reviews()
    except PartialFailure as outer:
        inner = outer.errors.get(0)
        if set(outer.errors) != {0} or not isinstance(inner, PartialFailure) or set(inner.errors) != {0}:
            raise
        skip = inner.errors[0]
        if not isinstance(skip, AgentError) or skip.kind != "skipped":
            raise
        return [inner.results, outer.results[1]["messages"][0]["text"]]""",
    )
    handle = await _start_job(stack, source)
    run_id = stack.run_id

    def waiting(attempt: int) -> bool:
        return any(
            n.kind == "inbox" and n.attempt == attempt and n.state is WorkflowNodeState.WAITING
            for n in stack.store.nodes(run_id)
        )

    await stack.until(lambda: waiting(1) and entered.is_set())
    reviewer = await _working_review(stack)
    await _amend(stack, run_id, source=candidate, reason="Retain the other branch")
    await stack.call(
        "workflow_write",
        action="skip",
        run_id=run_id,
        node_id=f"n{reviewer.seq}",
        reason="Enough evidence",
    )
    await stack.until(
        lambda: any(n.key == reviewer.key and n.state is WorkflowNodeState.FAILED for n in stack.store.nodes(run_id)),
    )
    [queued] = stack.store.amendments(run_id)
    assert queued.status == "queued"
    await stack.restart(kill=True)
    stack.engine.agents = stack._agents
    await stack.next_primary()
    await stack.until(lambda: waiting(2))
    await stack.call("workflow_write", action="steer", run_id=run_id, message="Continue with the evidence")
    done = await stack.engine.wait(run_id)
    [decision] = stack.store.amendments(run_id)
    assert (done.state, done.attempt, decision.status) == (WorkflowRunState.COMPLETED, 2, "applied")
    assert done.result == [[None], "Continue with the evidence"]
    assert len(model.requests) == 1
    await wait_for_status(stack.jobs, handle["job_id"], "completed")


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("parity_stack", [("filesystem",)], ids=["filesystem"], indirect=True)
@pytest.mark.parametrize("history", ["read", "continued-read", "continued-write"])
async def test_skip_checks_effects_across_reviewer_turns(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    history: str,
) -> None:
    """The reviewer can stop after a settled read, but not cleanly after a write in an earlier turn."""
    stack = parity_stack
    stack.engine.agents = stack._agents
    entered, continued = asyncio.Event(), asyncio.Event()

    async def hang(event: asyncio.Event) -> None:
        event.set()
        await asyncio.Future()

    workspace = stack.context.agent_workspace_root(create=True)
    (workspace / "notes.txt").write_text("Example review notes", encoding="utf-8")
    call = (
        tool_call("set_shared_state", "write", key="review", value="started")
        if history == "continued-write"
        else tool_call("read_file", "read", path="notes.txt")
    )
    model = stack.child_script(
        calls(call),
        [Await(partial(hang, entered)), *answer("never")],
        [Await(partial(hang, continued)), *answer("never after restart")],
    )
    stack.script_agents(monkeypatch)
    source = """\
from mindroom.workflow import AgentError, PartialFailure, agent, parallel

def reviews():
    return parallel(lambda: agent("Review"), lambda: "peer answer")

def main(args):
    return reviews()
"""
    candidate = source.replace(
        "    return reviews()",
        """    try:
        return reviews()
    except PartialFailure as exc:
        error = exc.errors.get(0)
        if set(exc.errors) != {0} or not isinstance(error, AgentError) or error.kind != "skipped":
            raise
        return exc.results""",
    )
    await _start_job(stack, source)
    run_id = stack.run_id
    await stack.until(lambda: entered.is_set() or stack.store.get_run(run_id).finished_at is not None)
    assert entered.is_set()
    if history == "continued-write":
        assert peers.all_state(stack.store, run_id) == {"review": "started"}
    else:
        assert any("Example review notes" in message.get_content_string() for message in model.requests[1].messages)
    if history != "read":
        await stack.restart(kill=True)
        stack.engine.agents = stack._agents
        await stack.next_primary()
        await stack.until(continued.is_set)
    reviewer = await _working_review(stack)
    assert (await _amend(stack, run_id, source=candidate, reason="Keep the other review"))["status"] == "queued"
    await stack.call(
        "workflow_write",
        action="skip",
        run_id=run_id,
        node_id=f"n{reviewer.seq}",
        attempt=reviewer.attempt,
        reason="Enough reviews",
    )
    done = await stack.engine.wait(run_id)
    [decision] = stack.store.amendments(run_id)
    if history == "continued-write":
        assert (decision.status, done.state) == ("overtaken", WorkflowRunState.FAILED)
        assert "AgentError(indeterminate)" in (done.error or "")
        assert peers.all_state(stack.store, run_id) == {"review": "started"}
    else:
        assert (decision.status, done.result) == ("applied", [None, "peer answer"])
    assert len(model.requests) == (2 if history == "read" else 3)
    assert stack.store.node_usage(run_id, reviewer.key, reviewer.generation)["tool_calls"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("uncached", [False, True], ids=["new-proof", "dirty-prefix"])
async def test_resumed_skip_keeps_identity_but_reconciles_wire_proof(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    uncached: bool,
) -> None:
    """An earlier changing result cannot unskip a reviewer or let an old timeout prove a new amendment."""
    stack = parity_stack
    stack.engine.agents = stack._agents
    entered = asyncio.Event()

    async def hang() -> None:
        entered.set()
        await asyncio.Future()

    model = stack.child_script([Await(hang), *answer("never")], answer("accidental retry"))
    stack.script_agents(monkeypatch)
    check = '    tool("counter", "count", cached=False)\n' if uncached else ""
    source = f"""\
from mindroom.workflow import AgentError, PartialFailure, agent, inbox, parallel, tool

def main(args):
{check}    return parallel(lambda: agent("Review", timeout=60), lambda: "peer answer")
"""
    handle = await _start_job(stack, source)
    run_id = stack.run_id
    await stack.until(entered.is_set)
    reviewer = await _working_review(stack)
    await stack.call(
        "workflow_write",
        action="skip",
        run_id=run_id,
        node_id=f"n{reviewer.seq}",
        reason="Enough reviews",
    )
    await wait_for_status(stack.jobs, handle["job_id"], "failed")
    replayed = source.replace("timeout=60", "timeout=90").replace(
        'lambda: "peer answer"',
        "lambda: inbox(wait_seconds=120)",
    )
    resume = json.loads(await stack.call("workflow_write", action="resume", run_id=run_id, source=replayed))

    def joined_review() -> bool:
        nodes = stack.store.nodes(run_id)
        return any(n.key == reviewer.key and n.attempt == 2 and n.ended_at for n in nodes) and any(
            n.kind == "inbox" and n.state is WorkflowNodeState.WAITING for n in nodes
        )

    await stack.until(joined_review)
    saved = stack.store.get_node(run_id, reviewer.key)
    assert saved is not None
    assert saved.generation == reviewer.generation
    assert saved.wire_digest != reviewer.wire_digest
    candidate = replayed.replace("timeout=90", "timeout=60").replace(
        '    return parallel(lambda: agent("Review", timeout=60), lambda: inbox(wait_seconds=120))',
        '''    try:
        return parallel(lambda: agent("Review", timeout=60), lambda: inbox(wait_seconds=120))
    except PartialFailure:
        return "must not apply"''',
    )
    assert (await _amend(stack, run_id, source=candidate, reason="Do not accept old proof"))["status"] == "queued"
    await stack.call("workflow_write", action="steer", run_id=run_id, message="Finish review")
    await wait_for_status(stack.jobs, resume["job_id"], "failed")
    done = await stack.engine.wait(run_id)
    [decision] = stack.store.amendments(run_id)
    assert (done.state, decision.status) == (WorkflowRunState.FAILED, "rejected")
    assert "Cannot verify the original request" in (decision.detail or "")
    assert "AgentError(skipped)" in (done.error or "")
    assert len(model.requests) == 1
    assert stack.counting_tool.calls == (2 if uncached else 0)
