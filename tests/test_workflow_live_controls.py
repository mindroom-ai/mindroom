"""Live amendment and recovery through the real worker, SDK, gateway and stores."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import pytest

from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.workflow_runs import amendments, nodes
from mindroom.workflow_runs.models import WorkflowRunState
from mindroom.workflow_runs.saved import save_source
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.test_workflow_local_integration import local_stack as local_stack  # noqa: PLC0414 - pytest fixture
from tests.tool_job_helpers import wait_for_status

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.script_runs.models import ScriptRunRecord
    from mindroom.workflow_runs.engine import WorkflowEngine
    from tests.test_workflow_local_integration import LocalWorkflowStack

pytestmark = pytest.mark.skipif(
    not background_script_supervision_supported(),
    reason="Local workflow runs require process supervision.",
)


async def _start_job(stack: LocalWorkflowStack, source: str, **arguments: object) -> dict[str, str]:
    handle = json.loads(await stack.call("workflow_write", action="start", source=source, **arguments))
    stack.run_id = handle["run_id"]
    return handle


@pytest.mark.asyncio
@pytest.mark.parametrize("matches", [False, True], ids=["reject-changed-write", "append-before-review"])
async def test_amend_at_successful_return(local_stack: LocalWorkflowStack, matches: bool) -> None:
    """The cut at return holds a replacement to the write that actually ran, even with caching disabled."""
    reached = asyncio.Event()
    release = asyncio.Event()

    async def hold() -> None:
        reached.set()
        await release.wait()

    local_stack.counting_tool.after_effect = hold
    original = """\
from mindroom.workflow import tool

def main(args):
    tool("counter", "append", cached=False, line=args.pop("line"))
    return "original report"
"""
    run = await local_stack.start(original, args={"line": "test"})
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await reached.wait()
        candidate = original.replace(
            '    return "original report"',
            '    tool("counter", "append", line="benchmark")\n    return "review report"',
        )
        if not matches:
            candidate = candidate.replace('args.pop("line")', '"changed"')
        receipt = json.loads(
            await local_stack.call(
                "workflow_write",
                action="amend",
                run_id=run.run_id,
                source=candidate,
                reason="Benchmark before review",
            ),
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
    assert done.result == ("review report" if matches else "original report")
    assert local_stack.counting_tool.lines == (["test", "benchmark"] if matches else ["test"])
    status = json.loads(await local_stack.call("workflow_read", action="get", run_id=run.run_id))
    [decision] = status["amendments"]
    assert decision["status"] == ("applied" if matches else "rejected")
    assert decision["id"] == receipt["id"]
    assert "source" not in decision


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
    reached, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        if local_stack.counting_tool.lines[-1] == "inspect":
            reached.set()
            await release.wait()

    local_stack.counting_tool.after_effect = hold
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
        receipt = json.loads(
            await local_stack.call(
                "workflow_write",
                action="amend",
                run_id=run.run_id,
                source=candidate,
                reason="benchmarks",
            ),
        )
        assert receipt["status"] == "queued"
    finally:
        release.set()
    done = await local_stack.engine.wait(run.run_id)
    assert done.error is None
    expected = [[8_400_000, "appended"], "appended"]
    assert done.result == ([*expected, "review"] if change == "valid" else expected)
    assert local_stack.counting_tool.lines == ["test", "inspect", "benchmark" if change == "valid" else "old cleanup"]
    assert local_stack.counting_tool.failures == 1
    assert any(node.result_file is not None for node in local_stack.store.nodes(run.run_id))


@pytest.mark.asyncio
async def test_accepted_prefix_survives_restart_but_explicit_resume_can_rerun_it(
    local_stack: LocalWorkflowStack,
    tmp_path: Path,
) -> None:
    """Restart launches the accepted source and keeps its uncached prefix, unlike an explicit resume."""
    reached, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        reached.set()
        await release.wait()

    marker = tmp_path / "accepted"
    local_stack.counting_tool.after_effect = hold
    original = """\
from mindroom.workflow import tool

def main(args):
    tool("counter", "append", cached=False, line="write")
    return "original"
"""
    handle = await _start_job(local_stack, original, args={"marker": str(marker)})
    run_id = local_stack.run_id
    try:
        await local_stack.until(reached.is_set)
        original_run = local_stack.store.get_run(run_id)
        candidate = "from pathlib import Path\nimport time\n" + original.replace(
            '    return "original"',
            """\
    tool("counter", "count")
    marker = Path(args["marker"])
    if not marker.exists():
        marker.touch()
        time.sleep(600)
    tool("counter", "append", line="benchmark")
    return "review"
""",
        )
        receipt = json.loads(
            await local_stack.call(
                "workflow_write",
                action="amend",
                run_id=run_id,
                source=candidate,
                reason="benchmarks",
            ),
        )
    finally:
        release.set()
    await local_stack.until(marker.exists)
    assert local_stack.store.get_run(run_id).revision == receipt["id"]

    await local_stack.restart(kill=True)
    await local_stack.next_primary()
    await wait_for_status(local_stack.jobs, handle["job_id"], "completed")
    recovered, nodes = local_stack.status(run_id)
    assert (recovered.attempt, recovered.owner, recovered.job_id, recovered.result) == (
        2,
        original_run.owner,
        original_run.job_id,
        "review",
    )
    assert local_stack.counting_tool.lines == ["write", "benchmark"]
    assert nodes[0].protected
    assert (nodes[0].generation, nodes[0].attempt) == (1, 2)

    resume = json.loads(
        await local_stack.call("workflow_write", action="resume", run_id=run_id, rerun=[f"n{nodes[0].seq}"]),
    )
    await wait_for_status(local_stack.jobs, resume["job_id"], "completed")
    assert local_stack.counting_tool.lines == ["write", "benchmark", "write", "benchmark"]
    assert local_stack.store.get_run(run_id).revision is None


@pytest.mark.asyncio
async def test_offer_and_applied_ack_retries_keep_the_same_continuation(
    local_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Losing both control replies still accepts the proposal once, including at a successful return."""
    reached, release = asyncio.Event(), asyncio.Event()
    dropped: set[type[Exception]] = set()
    finish = nodes.finish

    async def drop_once(
        engine: WorkflowEngine,
        attempt: ScriptRunRecord,
        *,
        result: object,
        error: str | None,
        continuation: str | None = None,
    ) -> None:
        try:
            await finish(engine, attempt, result=result, error=error, continuation=continuation)
        except (amendments.AmendmentOffer, amendments.AmendmentApplied) as response:
            if type(response) in dropped:
                raise
            dropped.add(type(response))
            msg = "Gateway lost the response."
            raise ScriptRuntimeUnavailableError(msg) from response

    async def hold() -> None:
        reached.set()
        await release.wait()

    monkeypatch.setattr(nodes, "finish", drop_once)
    local_stack.counting_tool.after_effect = hold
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
    done = await local_stack.engine.wait(run.run_id)
    assert (done.result, done.attempt, done.script_run_id) == ("new", 1, run.script_run_id)
    assert dropped == {amendments.AmendmentOffer, amendments.AmendmentApplied}
    assert local_stack.counting_tool.lines == ["test"]


@pytest.mark.asyncio
@pytest.mark.parametrize("crash", [False, True], ids=["cancel", "restart"])
async def test_interrupted_validation_cannot_wake_the_candidate(
    local_stack: LocalWorkflowStack,
    tmp_path: Path,
    crash: bool,
) -> None:
    """Cancellation overtakes the proposal; a lost worker leaves a durable rejection with a resubmit reason."""
    reached, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        reached.set()
        await release.wait()

    marker = tmp_path / "validating"
    local_stack.counting_tool.after_effect = hold
    source = 'from mindroom.workflow import tool\n\ndef main(args):\n    tool("counter", "append", line="test")\n    return "original"\n'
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
        await local_stack.restart(kill=True)
        await local_stack.next_primary()
        await wait_for_status(local_stack.jobs, handle["job_id"], "completed")
    else:
        await local_stack.call("workflow_write", action="cancel", run_id=run_id)
    run = local_stack.store.get_run(run_id)
    [decision] = local_stack.store.amendments(run_id)
    assert run.revision is None
    assert local_stack.counting_tool.lines == ["test"]
    if crash:
        assert (run.result, decision.status) == ("original", "rejected")
        assert "resubmit" in (decision.detail or "")
    else:
        assert (run.state, decision.status) == (WorkflowRunState.CANCELLED, "overtaken")


@pytest.mark.asyncio
async def test_second_amendment_keeps_both_prefixes_in_one_attempt(local_stack: LocalWorkflowStack) -> None:
    """A later amendment reuses the original and amended effects, fencing the now obsolete cleanup."""
    written = {line: asyncio.Event() for line in ("test", "benchmark")}
    release = {line: asyncio.Event() for line in written}

    async def hold() -> None:
        line = local_stack.counting_tool.lines[-1]
        if line in written:
            written[line].set()
            await release[line].wait()

    local_stack.counting_tool.after_effect = hold
    source = """\
from mindroom.workflow import tool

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
    tool("counter", "append", line="review")
    return "second edit"
""",
    )
    try:
        await local_stack.until(written["test"].is_set)
        await local_stack.call("workflow_write", action="amend", run_id=run.run_id, source=amended, reason="benchmark")
        release["test"].set()
        await local_stack.until(written["benchmark"].is_set)
        await local_stack.call("workflow_write", action="amend", run_id=run.run_id, source=second, reason="review")
    finally:
        for gate in release.values():
            gate.set()
    done = await local_stack.engine.wait(run.run_id)
    assert (done.result, done.attempt, done.script_run_id) == ("second edit", run.attempt, run.script_run_id)
    assert local_stack.counting_tool.lines == ["test", "benchmark", "review"]
    latest, first = local_stack.store.amendments(run.run_id)
    assert (first.status, latest.status, latest.from_digest) == ("applied", "applied", first.to_digest)
