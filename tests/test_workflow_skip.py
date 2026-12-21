"""Skip and recover live reviewers through the real worker, SDK, gateway and stores."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.matrix.users import AgentMatrixUser
from mindroom.script_runs.manager import ScriptRunManager
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_jobs.follow_ups import workflow_control_follow_up_id
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs import peers
from mindroom.workflow_runs.models import WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.saved import save_source
from mindroom.workflow_runs.structured import SCHEMA_TURNS
from tests.bot_helpers import make_test_agent_bot
from tests.fakes.scripted_model import Await, answer, calls, tool_call
from tests.support.common import SETTLE_TIMEOUT_SECONDS, TEST_PASSWORD
from tests.support.turn_deps import install_runtime_journal_support
from tests.test_workflow_local_integration import _amend, _serve_stack, _start_job
from tests.test_workflow_local_integration import local_stack as local_stack  # noqa: PLC0414 - pytest fixture
from tests.test_workflow_local_integration import parity_stack as parity_stack  # noqa: PLC0414 - pytest fixture
from tests.tool_job_helpers import intercept_job_saves, wait_for_status
from tests.workflow_helpers import CallFailed, HeldWrite

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from starlette.types import Message, Receive, Scope, Send

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.tool_jobs.runtime import BackgroundOutcome
    from mindroom.workflow_runs.models import WorkflowNode
    from tests.fakes.scripted_model import ScriptedModel
    from tests.test_workflow_local_integration import LocalWorkflowStack

pytestmark = pytest.mark.skipif(
    not background_script_supervision_supported(),
    reason="Local workflow runs require process supervision.",
)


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
    if mode == "handled-peer":
        group = _SKIP_GROUP.replace(
            'def reviews():\n    return parallel([lambda: agent("Independent review", name="reviewer") for _ in range(10)])',
            """def review_with_fallback():
    try:
        return agent("Independent review", agent_name="missing_reviewer")
    except AgentError as exc:
        if exc.kind != "refused":
            raise
        return tool("counter", "append", line="peer fallback")


def reviews():
    return parallel([review_with_fallback, *[lambda: agent("Independent review") for _ in range(9)]])""",
        )
        return _SKIP_ORIGINAL.replace(_SKIP_GROUP, group), _SKIP_HANDLER.replace(_SKIP_GROUP, group)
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
    *,
    peer_count: int,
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
        *(answer(f"Peer review {index + 1}") for index in range(peer_count)),
        answer("review summary"),
    )
    stack.script_agents(monkeypatch)
    return model, entered, stopped


def _expected_reviews(
    stack: LocalWorkflowStack,
    group_id: str,
    skipped_index: int,
    *,
    fallback: bool,
) -> list[object]:
    group = stack.store.node_by_id(stack.run_id, group_id)
    assert group is not None
    assert group.request["op"] == "parallel"
    assert group.members is not None
    # Match the settled results by lane, not by the order the model started its turns.
    results = {
        node.lane: node.result
        for node in stack.store.nodes(group.run_id)
        if node.kind == "agent" and node.state is WorkflowNodeState.COMPLETED
    }
    if fallback:
        results[group.members[0]] = "appended"
    results[group.members[skipped_index]] = None
    return [results[lane] for lane in group.members]


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("mode", ["prepared", "amend", "handled-peer", "saved", "changed-saved-args"])
async def test_live_skip_keeps_nine_reviews_and_continues(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """The child is stopped and its indexed error handled, but a changed saved call cannot take over."""
    stack = parity_stack
    peer_agents = 8 if mode == "handled-peer" else 9
    model, entered, stopped = _hold_one_reviewer(stack, monkeypatch, peer_count=peer_agents)
    workspace = stack.context.agent_workspace_root(create=True)
    source, candidate = _review_sources(workspace, mode)
    handle = await _start_job(stack, source, args={"round": 1}, max_concurrent=10)
    run_id = stack.run_id
    await stack.until(
        lambda: (
            entered.is_set()
            and sum(n.kind == "agent" and n.state is WorkflowNodeState.COMPLETED for n in stack.store.nodes(run_id))
            == peer_agents
            and (mode != "handled-peer" or stack.counting_tool.lines == ["peer fallback"])
        ),
    )
    listed = json.loads(await stack.call("workflow_read", action="get", run_id=run_id, nodes="all"))["nodes"]
    [straggler] = [node["id"] for node in listed if node["kind"] == "agent" and node["status"] == "running"]
    detail = json.loads(await stack.call("workflow_read", action="node", run_id=run_id, node_id=straggler))
    branch = detail["branch"]
    expected = _expected_reviews(stack, branch["group_id"], branch["index"], fallback=mode == "handled-peer")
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
    assert (receipt["run_id"], receipt["node_id"], receipt["attempt"]) == (run_id, straggler, 1)
    assert "not yet confirmed skipped" in receipt["message"]
    assert "automatically" in receipt["message"]
    done = await stack.engine.wait(run_id)
    assert json.loads(await stack.call("workflow_write", call_id="skip-review", **arguments)) == receipt
    settled = json.loads(await stack.call("workflow_read", action="node", run_id=run_id, node_id=straggler))
    assert (settled["error"]["kind"], settled["branch"]) == ("skipped", branch)
    [skip] = [item for item in stack.store.pending_control_decisions() if item.node_seq is not None]
    assert (skip.run_id, skip.op_id, f"n{skip.node_seq}", skip.attempt, skip.outcome) == (
        run_id,
        receipt["id"],
        straggler,
        1,
        "skipped",
    )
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
    assert done.result == {"reviews": expected, "summary": "review summary"}
    assert (len(model.requests), stack.counting_tool.lines) == (
        peer_agents + 2,
        [*{"saved": ["review cleanup"], "handled-peer": ["peer fallback"]}.get(mode, []), "review remaining results"],
    )
    await wait_for_status(stack.jobs, handle["job_id"], "completed")


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
async def test_skip_inside_saved_foreach_item_uses_the_outer_index(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inline saved calls are transparent to the foreach result and the indexed skip rescue."""
    stack = parity_stack
    model, entered, _ = _hold_one_reviewer(stack, monkeypatch, peer_count=0)
    workspace = stack.context.agent_workspace_root(create=True)
    save_source(workspace, "review", 'from mindroom.workflow import run\n\ndef main(args): return run("inner", args)\n')
    save_source(
        workspace,
        "inner",
        """\
from mindroom.workflow import agent, tool


def main(args):
    if args["prompt"] == "peer":
        return tool("counter", "append", cached=False, line="peer report")
    return agent(args["prompt"])
""",
    )
    source = """\
from mindroom.workflow import AgentError, PartialFailure, foreach, run


def reviews():
    return foreach(["peer", "review"], lambda prompt: run("review", {"prompt": prompt}))


def main(args):
    return reviews()
"""
    candidate = source.replace(
        "    return reviews()",
        """    try:
        return reviews()
    except PartialFailure as exc:
        if set(exc.errors) != {1} or not isinstance(exc.errors[1], AgentError) or exc.errors[1].kind != "skipped":
            raise
        return exc.results""",
    )
    handle = await _start_job(stack, source)
    run_id = handle["run_id"]
    await stack.until(entered.is_set)
    reviewer = await _working_review(stack)
    node_id = f"n{reviewer.seq}"
    detail = json.loads(await stack.call("workflow_read", action="node", run_id=run_id, node_id=node_id))
    group = stack.store.get_node(run_id, "@0")
    assert group is not None
    assert detail.get("branch") == {"group_id": f"n{group.seq}", "index": 1}
    assert (await _amend(stack, run_id, source=candidate, reason="Use the peer report"))["status"] == "queued"
    await stack.call("workflow_write", action="skip", run_id=run_id, node_id=node_id, reason="Enough")
    done = await stack.engine.wait(run_id)
    assert (done.state, done.result) == (WorkflowRunState.COMPLETED, ["appended", None])
    assert [decision.status for decision in stack.store.amendments(run_id)] == ["applied"]
    assert (len(model.requests), stack.counting_tool.lines) == (1, ["peer report"])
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


@asynccontextmanager
async def _draining_reviewer(
    stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[WorkflowNode, asyncio.Event]]:
    """Start a reviewer that cannot finish draining until the caller releases it."""
    stack.engine.agents = stack._agents
    entered, draining, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def reviewer_turn() -> None:
        entered.set()
        try:
            await asyncio.Future()
        finally:
            draining.set()
            await release.wait()

    stack.child_script([Await(reviewer_turn), *answer("unreachable")])
    stack.script_agents(monkeypatch)
    source = """\
from mindroom.workflow import agent, parallel

def main(args):
    return parallel(lambda: agent("Review"), lambda: "peer answer")
"""
    try:
        await _start_job(stack, source)
        await stack.until(entered.is_set)
        yield await _working_review(stack), draining
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("skip_requested", [False, True], ids=["stop-only", "skip-then-stop"])
async def test_stop_before_reviewer_drains_reports_only_an_accepted_skip(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    skip_requested: bool,
) -> None:
    """A Stop can settle the exact reviewer without a readable job outcome or proof of a clean skip."""
    stack = parity_stack
    monkeypatch.setattr(engine_module, "_STOP_SECONDS", 0.1)
    op_id = None
    async with _draining_reviewer(stack, monkeypatch) as (reviewer, draining):
        assert reviewer.handle is not None
        if skip_requested:
            receipt = json.loads(
                await stack.call(
                    "workflow_write",
                    action="skip",
                    run_id=stack.run_id,
                    node_id=f"n{reviewer.seq}",
                    reason="Enough reviews",
                ),
            )
            assert receipt["status"] == "requested"
            op_id = receipt["id"]
            await stack.until(draining.is_set)
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            ended = await stack.engine.cancel(stack.run_id, reason="Stopped.")
        assert ended.state is WorkflowRunState.CANCELLED
        assert draining.is_set()
        saved = stack.store.get_node(stack.run_id, reviewer.key)
        assert saved is not None
        assert saved.state is WorkflowNodeState.INDETERMINATE
        decisions = stack.store.pending_control_decisions()
    await wait_for_status(stack.jobs, reviewer.handle.ref, "cancelled")
    assert stack.store.pending_control_decisions() == decisions
    if skip_requested:
        [decision] = decisions
        assert (decision.op_id, decision.node_seq, decision.attempt, decision.outcome) == (
            op_id,
            reviewer.seq,
            reviewer.attempt,
            "indeterminate",
        )
    else:
        assert decisions == []


async def _restart_without_jobs(
    stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    skip_requested: bool,
) -> tuple[WorkflowNode, str | None]:
    """Shut down the workflow engine before the reviewer gets a chance to finish draining."""
    op_id = None
    async with _draining_reviewer(stack, monkeypatch) as (reviewer, draining):
        assert reviewer.handle is not None
        if skip_requested:
            receipt = json.loads(
                await stack.call(
                    "workflow_write",
                    action="skip",
                    run_id=stack.run_id,
                    node_id=f"n{reviewer.seq}",
                    reason="Private reason",
                ),
            )
            assert receipt["status"] == "requested"
            op_id = receipt["id"]
            await stack.until(draining.is_set)
            job = await stack.jobs.journal.tool_jobs("reader").load_by_id(reviewer.handle.ref)
            assert job is not None
            snapshot = json.loads(job.job_json)
            assert snapshot["status"] == "cancel_requested"
            assert snapshot["adapter"]["workflow_skip"]["id"] == op_id
            assert snapshot["adapter"]["workflow_skip"]["attempt"] == reviewer.attempt
        await stack.engine.close()
    await stack.restart(jobs_enabled=False)
    return reviewer, op_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workflow_database", "journal_database"),
    [("sqlite", "sqlite"), ("postgres", "postgres")],
    indirect=True,
    ids=["sqlite", "postgres"],
)
@pytest.mark.parametrize("skip_requested", [False, True], ids=["stop-only", "skip-then-stop"])
async def test_stop_after_disabling_jobs_hands_off_only_an_accepted_skip(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    journal_database: Callable[[], EventJournalStore],
    monkeypatch: pytest.MonkeyPatch,
    *,
    skip_requested: bool,
) -> None:
    """Only the committed skip is reported, even though Stop cannot determine what the reviewer did."""
    async with _serve_stack(tmp_path, workflow_database, job_journal=journal_database) as stack:
        reviewer, op_id = await _restart_without_jobs(stack, monkeypatch, skip_requested=skip_requested)
        assert get_background_runtime(stack.context.runtime_paths) is None
        assert stack.store.get_node(stack.run_id, reviewer.key) == reviewer
        assert reviewer.handle is not None
        job_id = reviewer.handle.ref
        journal = journal_database()
        reader = journal.tool_jobs("reader")
        before = await reader.load_by_id(job_id)
        assert before is not None

        async def load_field(requested_id: str, field: str) -> object:
            assert requested_id == job_id
            return await journal.load_tool_job_adapter_field(requested_id, field)

        stack.engine.load_job_adapter_field = load_field
        result = json.loads(await stack.call("workflow_write", action="cancel", run_id=stack.run_id))
        assert result["status"] == "interrupted"
        assert await reader.load_by_id(job_id) == before
        saved = stack.store.get_node(stack.run_id, reviewer.key)
        assert saved is not None
        assert saved.state is WorkflowNodeState.INDETERMINATE
        decisions = stack.store.pending_control_decisions()
        assert [(d.op_id, d.node_seq, d.attempt, d.outcome) for d in decisions] == (
            [(op_id, reviewer.seq, reviewer.attempt, "indeterminate")] if skip_requested else []
        )

        bot = make_test_agent_bot(
            AgentMatrixUser(
                agent_name="watcher",
                user_id="@watcher:example.test",
                display_name="Watcher",
                password=TEST_PASSWORD,
            ),
            stack.context.config,
            journal_store=journal,
        )
        install_runtime_journal_support(bot)
        runtime = bot.orchestrator._workflow_runtime
        resolver = runtime.script_runtime.resolver
        monkeypatch.setattr(type(resolver), "is_authorized", lambda *_, **__: True)
        monkeypatch.setattr(type(resolver), "serving_bot", lambda *_: bot)
        try:
            principal = bot.journal_principal()
            await replace(runtime, engine=stack.engine)._handoff_control_decisions()
            events = await principal.pending()
            if op_id is not None:
                [event] = events
                assert event.event_id == workflow_control_follow_up_id(stack.run_id, op_id)
                assert "may have had effects" in str(event.source["workflow_control"])
                assert "Private reason" not in repr(event.source)
            else:
                assert events == ()

            await stack.restart(jobs_enabled=True)
            await stack.recover()
            assert stack.store.pending_control_decisions() == []
            await replace(runtime, engine=stack.engine)._handoff_control_decisions()
            assert await principal.pending() == events
        finally:
            runtime.engine.store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
async def test_durable_revocation_rejects_fresh_skip_but_keeps_its_prior_receipt(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plugin reload revokes calls before it cleans up the workflow and its reviewers."""
    stack = parity_stack
    stack.engine.agents = stack._agents
    entered, release = asyncio.Queue[None](), asyncio.Event()

    async def hang() -> None:
        entered.put_nowait(None)
        try:
            await asyncio.Future()
        finally:
            await release.wait()

    stack.child_script(*([Await(hang), *answer("never")] for _ in range(2)))
    stack.script_agents(monkeypatch)
    handle = await _start_job(
        stack,
        "from mindroom.workflow import agent, parallel\n\n"
        'def main(args): return parallel(lambda: agent("A"), lambda: agent("B"))\n',
    )
    run_id = handle["run_id"]

    def reviewers() -> list[WorkflowNode]:
        return [node for node in stack.store.nodes(run_id) if node.handle and node.handle.dispatched]

    try:
        await stack.until(lambda: entered.qsize() == 2 and len(reviewers()) == 2)
        accepted, fresh = reviewers()
        assert fresh.handle is not None
        before = stack.jobs.retained_job(fresh.handle.ref)
        assert before is not None
        assert before.status == "running"
        receipt = await stack.call(
            "workflow_write",
            action="skip",
            run_id=run_id,
            node_id=f"n{accepted.seq}",
            reason="Enough",
            call_id="prior",
        )
        run = stack.store.get_run(run_id)
        assert run.script_run_id is not None
        assert isinstance(stack.scripts, ScriptRunManager)
        revoked = await asyncio.to_thread(stack.scripts.request_revocation, run.script_run_id, reason="Plugin reload")
        assert not revoked.accepts_calls
        assert stack.engine.launch_for(run) is not None

        with pytest.raises(CallFailed, match="no longer accepting live controls"):
            await stack.call(
                "workflow_write",
                action="skip",
                run_id=run_id,
                node_id=f"n{fresh.seq}",
                reason="Too late",
                call_id="new",
            )
        assert stack.jobs.retained_job(fresh.handle.ref) == before
        assert (
            await stack.call(
                "workflow_write",
                action="skip",
                run_id=run_id,
                node_id=f"n{accepted.seq}",
                reason="Enough",
                call_id="prior",
            )
            == receipt
        )
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("shutdown_at", ["before-finish", "during-offer", "without-proposal"])
async def test_orderly_restart_after_skip(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    shutdown_at: str,
) -> None:
    """Preserve a queued rescue but drain an ordinary failure, without replaying the peer's effect."""
    stack = parity_stack
    model, entered, _ = _hold_one_reviewer(stack, monkeypatch, peer_count=0)
    assert stack.served is not None
    app = stack.served.middleware_stack or stack.served.build_middleware_stack()
    response: asyncio.Future[int] = asyncio.get_running_loop().create_future()

    async def observe_finish(scope: Scope, receive: Receive, send: Send) -> None:
        if response.done() or scope["type"] != "http" or not scope["path"].endswith("/finish"):
            await app(scope, receive, send)
            return
        if shutdown_at != "during-offer":
            stack.engine.begin_shutdown()

        async def record(message: Message) -> None:
            if message["type"] == "http.response.start" and not response.done():
                response.set_result(message["status"])
            await send(message)

        await app(scope, receive, record)

    monkeypatch.setattr(stack.served, "middleware_stack", observe_finish)
    hold = (
        HeldWrite(
            stack.store,
            "decide_amendment",
            monkeypatch,
            lambda *_, **kw: kw.get("skipped_group") is not None,
        )
        if shutdown_at == "during-offer"
        else None
    )
    source = """\
from mindroom.workflow import AgentError, PartialFailure, agent, parallel, tool


def reviews():
    return parallel(lambda: agent("Review"), lambda: tool("counter", "append", cached=False, line="peer report"))


def main(args):
    return reviews()
"""
    candidate = source.replace(
        "    return reviews()",
        """    try:
        return reviews()
    except PartialFailure as exc:
        if set(exc.errors) != {0} or not isinstance(exc.errors[0], AgentError) or exc.errors[0].kind != "skipped":
            raise
        return exc.results""",
    )
    handle = await _start_job(stack, source)
    run_id = stack.run_id
    await stack.until(entered.is_set)
    reviewer = await _working_review(stack)
    queued = shutdown_at != "without-proposal"
    if queued:
        await _amend(stack, run_id, source=candidate, reason="Keep the peer report")
    await stack.call("workflow_write", action="skip", run_id=run_id, node_id=f"n{reviewer.seq}", reason="Enough")
    if hold is not None:
        try:
            await hold.reached()
            stack.engine.begin_shutdown()
        finally:
            await hold.release()
    assert await asyncio.wait_for(response, SETTLE_TIMEOUT_SECONDS) == (503 if queued else 200)
    assert (stack.store.get_run(run_id).finished_at is None) == queued
    assert [decision.status for decision in stack.store.amendments(run_id)] == (["queued"] if queued else [])

    await stack.restart()
    stack.engine.agents = stack._agents
    await stack.next_primary()
    done = await stack.engine.wait(run_id)
    if queued:
        assert (done.state, done.attempt, done.result) == (WorkflowRunState.COMPLETED, 2, [None, "appended"])
        assert [decision.status for decision in stack.store.amendments(run_id)] == ["applied"]
    else:
        assert (done.state, done.attempt) == (WorkflowRunState.FAILED, 1)
        assert "AgentError(skipped)" in (done.error or "")
    assert (len(model.requests), stack.counting_tool.lines) == (1, ["peer report"])
    await wait_for_status(stack.jobs, handle["job_id"], "completed" if queued else "failed")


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
@pytest.mark.parametrize("outcome", ["plain-answer", "corrected-after-restart", "correction-fails"])
async def test_skip_reports_the_answer_that_won_the_job_race(
    local_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """A result ready while cancellation is being saved stays the review, even across schema correction."""
    stack = local_stack
    stack.engine.agents = stack._agents
    entered, release, answered, correcting = (asyncio.Event() for _ in range(4))

    async def first_turn() -> None:
        entered.set()
        await release.wait()

    async def correction_turn() -> None:
        correcting.set()
        await asyncio.Future()

    corrections = (
        [answer("invalid again")] * (SCHEMA_TURNS - 1)
        if outcome == "correction-fails"
        else [[Await(correction_turn), *answer("unreachable")], answer('"corrected review"')]
    )
    stack.child_script([Await(first_turn), *answer("the review")], *corrections)
    stack.script_agents(monkeypatch)
    schema = ', schema={"type": "string"}' if outcome != "plain-answer" else ""
    source = f"""\
from mindroom.workflow import agent, parallel

def main(args):
    return parallel(lambda: agent("Review"{schema}), lambda: "peer answer")
"""
    start = stack.jobs.start

    async def track_answer(
        job_id: str,
        *,
        operation: Callable[[], Awaitable[BackgroundOutcome]],
        **options: Any,  # noqa: ANN401
    ) -> object:
        async def watch() -> BackgroundOutcome:
            outcome = await operation()
            if options.get("kind") == "delegation" and not answered.is_set():
                assert outcome.status == "completed"
                answered.set()
            return outcome

        return await start(job_id, operation=watch, **options)

    async def save_request(job: dict[str, object], _payload: object) -> None:
        if job["status"] == "cancel_requested":
            release.set()
            await asyncio.wait_for(answered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

    monkeypatch.setattr(stack.jobs, "start", track_answer)
    await _start_job(stack, source)
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await entered.wait()
        reviewer = await _working_review(stack)
        with monkeypatch.context() as write:
            intercept_job_saves(write, before=save_request)
            receipt = json.loads(
                await stack.call(
                    "workflow_write",
                    action="skip",
                    run_id=stack.run_id,
                    node_id=f"n{reviewer.seq}",
                    attempt=reviewer.attempt,
                    reason="Enough reviews",
                ),
            )
        assert receipt["status"] == "requested"
        if outcome == "corrected-after-restart":
            await correcting.wait()
            assert not stack.store.pending_control_decisions()
            await stack.restart(kill=True)
            stack.engine.agents = stack._agents
            await stack.next_primary()
        done = await stack.engine.wait(stack.run_id)
    if outcome == "correction-fails":
        assert done.state is WorkflowRunState.FAILED
        assert "AgentError(schema)" in (done.error or "")
    else:
        expected = "the review" if outcome == "plain-answer" else "corrected review"
        assert done.result == [expected, "peer answer"]
    [skip] = stack.store.pending_control_decisions()
    assert (skip.op_id, skip.node_seq, skip.attempt, skip.outcome) == (
        receipt["id"],
        reviewer.seq,
        reviewer.attempt,
        "failed" if outcome == "correction-fails" else "completed",
    )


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
    [skip] = [item for item in stack.store.pending_control_decisions() if item.node_seq is not None]
    assert (skip.node_seq, skip.attempt, skip.outcome) == (
        reviewer.seq,
        reviewer.attempt,
        "indeterminate" if history == "continued-write" else "skipped",
    )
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
    [skip] = stack.store.pending_control_decisions()
    stack.store.retire_control_decision(skip)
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
    assert stack.store.pending_control_decisions() == []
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


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
async def test_changed_prefix_keeps_a_skip_that_drained_during_shutdown(
    parity_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary recovery must keep a clean skip even if its job outlived the old workflow watcher."""
    stack = parity_stack
    stack.engine.agents = stack._agents
    entered, draining, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def hang() -> None:
        entered.set()
        try:
            await asyncio.Future()
        finally:
            draining.set()
            await release.wait()

    model = stack.child_script([Await(hang), *answer("never")], answer("accidental retry"))
    stack.script_agents(monkeypatch)
    source = """\
from mindroom.workflow import AgentError, PartialFailure, agent, parallel, tool


def review():
    tool("counter", "count", cached=False)
    return agent("Review")


def main(args):
    try:
        return parallel(review, lambda: tool("counter", "append", line="peer report"))
    except PartialFailure as exc:
        error = exc.errors.get(0)
        if set(exc.errors) != {0} or not isinstance(error, AgentError) or error.kind != "skipped":
            raise
        return exc.results
"""
    handle = await _start_job(stack, source)
    run_id = handle["run_id"]
    await stack.until(entered.is_set)
    reviewer = await _working_review(stack)
    assert reviewer.handle is not None
    await stack.until(lambda: any(n.result == "appended" for n in stack.store.nodes(run_id)))
    try:
        await stack.call("workflow_write", action="skip", run_id=run_id, node_id=f"n{reviewer.seq}", reason="Enough")
        await stack.until(draining.is_set)
        await stack.engine.close()
    finally:
        release.set()
    await wait_for_status(stack.jobs, reviewer.handle.ref, "cancelled")
    saved = stack.store.get_node(run_id, reviewer.key)
    assert saved is not None
    assert (saved.state, saved.digest) == (WorkflowNodeState.RUNNING, reviewer.digest)
    assert stack.store.amendments(run_id) == []

    await stack.restart()
    stack.engine.agents = stack._agents
    await stack.next_primary()
    done = await stack.engine.wait(run_id)
    assert (done.state, done.attempt) == (WorkflowRunState.COMPLETED, 2)
    assert (stack.counting_tool.calls, stack.counting_tool.lines) == (3, ["peer report"])
    assert (done.result, len(model.requests)) == ([None, "appended"], 1)
