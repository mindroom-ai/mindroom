"""A run's cost limit: stopping at the limit, resuming with a higher limit, and the large-run notice."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
from contextlib import AsyncExitStack, suppress
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from mindroom.budgets.run_budget import (
    BudgetLimit,
    RunCostBudget,
    lookup_workflow_budget_binding,
    run_cost_budget_scope,
)
from mindroom.config.models import ModelPricing
from mindroom.delegation import recovery as child_recovery
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import (
    DelegationPendingError,
    NodeAdmission,
    budget_for_child_admission,
    child_run_context,
    detached_child_run_scope,
    prepare_child_turn,
    running_child_id,
    start_child_turn,
)
from mindroom.delegation.storage import probe_child_storage
from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.usage import Decoded
from mindroom.matrix.event_types import WORKFLOW_QUESTION_CONTENT_KEY, WORKFLOW_RUN_CONTENT_KEY
from mindroom.script_runs import manager as manager_module
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.models import ScriptRunState
from mindroom.script_runs.reasons import PLUGIN_TOOLS_CHANGED
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_system import tool_calls
from mindroom.workflow_runs import agent_nodes
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs import nodes as nodes_module
from mindroom.workflow_runs.limits import WorkflowLimits, receive_workflow_attempt_cost, run_usage
from mindroom.workflow_runs.models import WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.start import reserve_workflow
from mindroom.workflow_runs.structured import SCHEMA_TURNS
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.test_workflow_local_integration import local_stack  # noqa: F401 - pytest fixture
from tests.workflow_helpers import CallFailed, NodeFailed, WorkflowStack, tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.usage import MessageMetrics
    from mindroom.script_runs.models import ScriptRunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workflow_runs.agent_nodes import BudgetCheckpoint
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import NodeReceipt, NodeRequest, WorkflowNode, WorkflowRun
    from mindroom.workflow_runs.store import UsageSummary
    from tests.test_workflow_local_integration import LocalWorkflowStack

_LIMIT = {"max_cost_usd": 1.0, "max_concurrent": 2}


def _usd(amount: float) -> MessageMetrics:
    """Return the usage of one request that costs *amount*: the model costs 1 USD per million input tokens."""
    return usage(round(amount * 1_000_000), 0)


def _turn(amount: float = 0.6) -> list[Any]:
    return answer("done", _usd(amount))


@pytest_asyncio.fixture
async def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """The harness with a room, the real job runtime and scripted agents on a priced model; no run is started."""
    options = {"extra_tools": ("workflow",), "require_approval": (), "pricing": ModelPricing(input=1, output=2)}
    with workflow_stack(tmp_path, other_agents=("helper",), delegate_to=("helper",), **options) as stack:
        monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
        monkeypatch.setattr(agent_nodes, "RECHECK_SECONDS", 0.05)
        monkeypatch.setattr(manager_module, "background_script_supervision_supported", lambda: True)
        stack.show()
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        yield stack
        await stack.close()


async def _agent(stack: WorkflowStack, index: int) -> str:
    """Make the agent call at `@index` and return its state as the call was answered."""
    return (await stack.submit(f"@{index}", "agent", {"prompt": f"Look into part {index}."})).state


def _states(stack: WorkflowStack) -> dict[str, str]:
    return {node.key: node.state.value for node in stack.store.nodes(stack.run_id)}


def _questions(stack: WorkflowStack) -> list[dict[str, Any]]:
    assert stack.room is not None
    return stack.room.carried(WORKFLOW_QUESTION_CONTENT_KEY)


def _cards(stack: WorkflowStack) -> list[dict[str, Any]]:
    assert stack.room is not None
    return stack.room.carried(WORKFLOW_RUN_CONTENT_KEY)


async def _settled(stack: WorkflowStack, *keys: str) -> None:
    done = (WorkflowNodeState.COMPLETED, WorkflowNodeState.FAILED, WorkflowNodeState.CANCELLED)
    await stack.until(lambda: all(stack.store.get_node(stack.run_id, key).state in done for key in keys))


async def _over_the_limit(stack: WorkflowStack, later: asyncio.Event | None = None) -> asyncio.Event:
    """Start four agents of a run with a limit of 1 USD: one spends 1.20, one still runs, two wait for a place.

    The two that wait spend nothing before *later* is set, when it is given.
    """
    await stack.start(**_LIMIT)
    first, gate = asyncio.Event(), asyncio.Event()
    held = [] if later is None else [Await(later.wait)]
    model = stack.child_script(
        [Await(first.wait), *_turn(1.2)],
        [Await(gate.wait), *_turn()],
        [*held, *_turn()],
        [*held, *_turn()],
    )
    assert await _agent(stack, 0) == "running"
    await stack.until(lambda: len(model.requests) == 1)
    assert await _agent(stack, 1) == "running"
    await stack.until(lambda: len(model.requests) == 2)
    assert [await _agent(stack, index) for index in (2, 3)] == ["queued", "queued"]
    first.set()
    await stack.until(lambda: "completed" in _states(stack).values() and len(model.requests) >= 2)
    assert len(model.requests) == 2
    return gate


@pytest.mark.asyncio
async def test_standalone_parallel_nodes_share_one_workflow_cap(stack: WorkflowStack) -> None:
    """Four standalone nodes share the cap, not four equal slices; at the cap no further request starts."""
    await stack.start(max_cost_usd=1, max_concurrent=4)
    first, next_request, siblings = asyncio.Event(), asyncio.Event(), asyncio.Event()
    model = stack.child_script(
        [Await(first.wait), *calls(tool_call("read_peer_messages", "first"), metrics=_usd(0.26))],
        [Await(siblings.wait), *_turn(0.10)],
        [Await(siblings.wait), *_turn(0.10)],
        [Await(siblings.wait), *_turn(0.34)],
        [Await(next_request.wait), *calls(tool_call("read_peer_messages", "second"), metrics=_usd(0.20))],
        answer("No further request"),
    )
    receipt = await stack.submit("@0", "agent", {"prompt": "Continue after the first quarter"})
    await stack.until(lambda: len(model.requests) == 1)
    for i in range(1, 4):
        assert await _agent(stack, i) == "running"
        await stack.until(lambda count=i + 1: len(model.requests) == count)
    first.set()
    await stack.until(lambda: len(model.requests) == 5)
    assert model.requests[-1].tools  # Alone at $0.26, this is not a tool-free wrap-up.

    siblings.set()
    await _settled(stack, "@1", "@2", "@3")
    next_request.set()
    await stack.settled(receipt)
    assert len(model.requests) == 5
    assert run_usage(stack.store, stack.run_id)["cost_usd"] == pytest.approx(1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("second_spend", [0.10, 0.20], ids=["at-cap", "in-flight-overshoot"])
async def test_recovered_workflow_enforces_remaining_cap_between_requests(
    stack: WorkflowStack,
    second_spend: float,
) -> None:
    """A continued job subtracts prior durable spend and stops at the first request boundary at or above its cap."""
    stack.continues = lambda job: job.kind == "workflow"
    await stack.call("workflow_write", action="start", source="def main(args): return 1", max_cost_usd=0.50)
    await stack.until(lambda: any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs()))
    (run,) = stack.store.list_runs()
    stack.run_id = run.run_id
    assert run.job_id is not None
    stack.child_script(_turn(0.20))
    assert await stack.result("@0", "agent", {"prompt": "Prior spend"}) == "done"
    assert lookup_workflow_budget_binding(run.run_id) is not None

    await stack.restart()
    assert lookup_workflow_budget_binding(run.run_id) is None
    await stack.next_primary()
    assert stack.store.get_run(run.run_id).attempt == 2
    binding = lookup_workflow_budget_binding(run.run_id)
    assert binding is not None
    assert binding.budget.remaining_for_child(None) == pytest.approx(0.30)
    model = stack.child_script(
        calls(tool_call("read_peer_messages", "first"), metrics=_usd(0.20)),
        calls(tool_call("read_peer_messages", "second"), metrics=_usd(second_spend)),
        answer("Must not start", _usd(0.20)),
    )
    receipt = await stack.submit("@1", "agent", {"prompt": "Use remaining allowance"})
    await stack.settled(receipt)

    assert [bool(request.tools) for request in model.requests] == [True, True]
    assert run_usage(stack.store, run.run_id)["cost_usd"] == pytest.approx(0.40 + second_spend)


@pytest.mark.skipif(not background_script_supervision_supported(), reason="Local scripts require process supervision.")
@pytest.mark.parametrize("session", [False, True], ids=["agent", "session"])
@pytest.mark.parametrize("schema", [None, {"type": "boolean"}], ids=["text", "structured"])
@pytest.mark.parametrize("stop_reason", [None, "cost_limit"], ids=["clean", "wrap-up"])
@pytest.mark.asyncio
async def test_agent_stop_reason_opt_in_for_fresh_and_replayed_turns(
    local_stack: LocalWorkflowStack,  # noqa: F811 - pytest fixture
    monkeypatch: pytest.MonkeyPatch,
    *,
    session: bool,
    schema: dict[str, str] | None,
    stop_reason: str | None,
) -> None:
    """A clean or budget-limited turn gives the same answer with or without metadata, including on replay."""
    local_stack.context.config.models["default"].pricing = ModelPricing(input=1, output=2)
    local_stack.show()
    local_stack.engine.agents = local_stack._agents
    local_stack.script_agents(monkeypatch)
    steps = [calls(tool_call("text", "inspect", size=1), metrics=_usd(0.092))] if stop_reason else []
    model = local_stack.child_script(*steps, answer("false", _usd(0.005)))
    source = """\
from mindroom.workflow import agent, spawn

def main(args):
    include = INCLUDE_STOP_REASON
    options = {"schema": args["schema"]}
    if include:
        options["include_stop_reason"] = True
    if args["session"]:
        reply = spawn("reviewer", max_cost_usd=0.10).ask("Report", **options)
    else:
        reply = agent("Report", max_cost_usd=0.10, **options)
    return [reply.answer, reply.stop_reason] if include else reply
"""
    # Both APIs and both answer types opt in on a fresh turn in one case and on replay in the other.
    fresh_include = session != (schema is not None)
    run = await local_stack.start(
        source.replace("INCLUDE_STOP_REASON", str(fresh_include)),
        args={"session": session, "schema": schema},
    )
    done = await local_stack.engine.wait(run.run_id)
    plain = False if schema is not None else "false"
    wrapped = [plain, stop_reason]
    assert (done.state, done.result) == (WorkflowRunState.COMPLETED, wrapped if fresh_include else plain), done.error
    assert len(model.requests) == len(steps) + 1

    await local_stack.resume(run.run_id, source=source.replace("INCLUDE_STOP_REASON", str(not fresh_include)))
    replayed = await local_stack.engine.wait(run.run_id)
    assert (replayed.state, replayed.result) == (WorkflowRunState.COMPLETED, plain if fresh_include else wrapped), (
        replayed.error
    )
    assert len(model.requests) == len(steps) + 1


@pytest.mark.skipif(not background_script_supervision_supported(), reason="Local scripts require process supervision.")
@pytest.mark.parametrize("format_spec", ["", "d"], ids=["report", "format_error"])
@pytest.mark.asyncio
async def test_final_agent_over_budget_can_attempt_to_report(
    local_stack: LocalWorkflowStack,  # noqa: F811 - pytest fixture
    monkeypatch: pytest.MonkeyPatch,
    format_spec: str,
) -> None:
    """The SDK can report either a result or a formatting error after its last agent crosses the cap."""
    local_stack.context.config.models["default"].pricing = ModelPricing(input=1, output=2)
    local_stack.show()
    local_stack.engine.agents = local_stack._agents
    local_stack.script_agents(monkeypatch)
    model = local_stack.child_script(_turn(1.2))
    run = await local_stack.start(
        """\
from mindroom.workflow import agent

def main(args):
    answer = agent("Make a finding.")
    return {"report": f"Finding: {answer.upper():{args['format_spec']}}"}
""",
        args={"format_spec": format_spec},
        **_LIMIT,
    )

    done = await local_stack.engine.wait(run.run_id)
    if format_spec:
        assert (done.state, done.result) == (WorkflowRunState.FAILED, None)
        assert done.error is not None
        assert "ValueError: Unknown format code 'd'" in done.error
    else:
        assert (done.state, done.result) == (WorkflowRunState.COMPLETED, {"report": "Finding: DONE"}), done.error
    assert len(model.requests) == 1
    assert run_usage(local_stack.store, run.run_id)["cost_usd"] == pytest.approx(1.2)


@pytest.mark.skipif(not background_script_supervision_supported(), reason="Local scripts require process supervision.")
@pytest.mark.asyncio
async def test_finish_refuses_a_partial_result_after_the_final_agent_crosses_the_budget(
    local_stack: LocalWorkflowStack,  # noqa: F811 - pytest fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caught local error after the final agent settles still makes the report unclean."""
    local_stack.context.config.models["default"].pricing = ModelPricing(input=1, output=2)
    local_stack.show()
    local_stack.engine.agents = local_stack._agents
    local_stack.script_agents(monkeypatch)
    local_stack.child_script(_turn(1.2))
    run = await local_stack.start(
        """\
from mindroom.workflow import PartialFailure, agent, foreach

def main(args):
    agent("Make a finding.")
    try:
        return foreach([1, 0], lambda n: 1 // n)
    except PartialFailure as e:
        return e.ok
""",
        **_LIMIT,
    )

    done = await local_stack.engine.wait(run.run_id)
    assert (done.state, done.result, done.error) == (
        WorkflowRunState.INTERRUPTED,
        None,
        "Stopped at the cost limit ($1.20 of $1.00).",
    )


@pytest.mark.parametrize(
    ("kind", "args"),
    [
        ("agent", {"prompt": "More work"}),
        ("tool", tool_args("counter", "append", line="not run")),
        ("tool", tool_args("delegate", "run_subagent", agent_name="helper", task="More work")),
        ("sleep", {"seconds": 60}),
        ("ask", {"question": "More input?"}),
        ("inbox", {"wait_seconds": 60}),
    ],
    ids=["agent", "tool", "gated-agent", "sleep", "ask", "inbox"],
)
@pytest.mark.asyncio
async def test_call_after_clean_over_budget_drain_is_refused(
    stack: WorkflowStack,
    kind: str,
    args: dict[str, object],
) -> None:
    """Finish grace is not permission to start more work or begin a blocking wait."""
    await stack.start(**_LIMIT)
    model = stack.child_script(_turn(1.2))
    assert await stack.result("@0", "agent", {"prompt": "Final work"}) == "done"
    await stack.maintain()
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING

    assert (await stack.submit("@1", kind, args)).state == "queued"
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)
    refused = stack.store.get_node(stack.run_id, "@1")
    assert refused is not None
    assert (refused.state, refused.handle, refused.waiting_on) == (WorkflowNodeState.CANCELLED, None, None)
    assert len(model.requests) == 1
    assert stack.counting_tool.lines == []
    assert _questions(stack) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("first_spend", [0.10, 0.04], ids=["exhausted", "headroom"])
async def test_schema_retries_share_explicit_node_cap(stack: WorkflowStack, first_spend: float) -> None:
    """Settled usage from the first answer reduces or forbids a schema correction's own cap."""
    await stack.start()
    draft = "wrong\nMINDROOM_AGENT_CLI_TOKEN=example-secret"
    model = stack.child_script(answer(draft, _usd(first_spend)), answer('{"ok": true}', _usd(0.01)))
    request = {"prompt": "Answer with JSON", "schema": {"type": "object"}, "max_cost_usd": 0.10}
    if first_spend == 0.10:
        with pytest.raises(NodeFailed, match="cost-limited agent") as failure:
            await stack.result("@0", "agent", request)
        assert failure.value.kind == "schema"
        assert failure.value.receipt.result is None
        message = str(failure.value)
        assert "Partial text (not a final answer):\nwrong\nMINDROOM_AGENT_CLI_TOKEN=***redacted***" in message
        assert "example-secret" not in message
        assert len(model.requests) == 1
    else:
        assert await stack.result("@0", "agent", request) == {"ok": True}
        assert len(model.requests) == 2
        assert delegation_child(stack.node_job("@0")).max_cost_usd == pytest.approx(0.06)


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_cap", [1, None], ids=["capped-caller", "uncapped-caller"])
async def test_inline_workflow_reports_budget_stop_between_nodes(
    stack: WorkflowStack,
    caller_cap: float | None,
) -> None:
    """The workflow's exhausted cap is not the receiving caller's admission headroom."""
    model = stack.child_script(_turn(0.10))
    budget = RunCostBudget(caller_cap) if caller_cap is not None else None
    async with asyncio.TaskGroup() as tasks:
        with run_cost_budget_scope(budget):
            tool_result = tasks.create_task(
                stack.call(
                    "workflow_write",
                    depth=1,
                    action="start",
                    source="def main(args): return 1",
                    max_cost_usd=0.10,
                ),
            )
        await stack.until(
            lambda: tool_result.done() or any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs()),
        )
        (run,) = stack.store.list_runs()
        assert run.job_id is None
        stack.run_id = run.run_id
        assert await stack.result("@0", "agent", {"prompt": "First"}) == "done"
        await stack.submit("@1", "agent", {"prompt": "Second"})

    report = json.loads(tool_result.result())
    assert len(model.requests) == 1
    assert report["status"] == "interrupted"
    facts = report["budget_stopped"]
    if caller_cap is None:
        assert not {"run_cap_usd", "child_spend_usd"} & facts.keys()
    else:
        assert facts["run_cap_usd"] == caller_cap
        assert facts["child_spend_usd"] == pytest.approx(0.10)
    assert facts["limiting_scope"] == "explicit_cap"
    assert (facts["binding_spend_usd"], facts["binding_cap_usd"], facts["binding_remaining_usd"]) == (0.10, 0.10, 0)
    remaining = pytest.approx(0.65) if caller_cap is not None else None
    assert facts["child_remaining_usd"] == remaining
    assert facts["can_admit_children"] is True


async def _managed_budget_run(stack: WorkflowStack, cap: float | None = 0.10) -> str:
    handle = json.loads(
        await stack.call("workflow_write", action="start", source="def main(args): return 1", max_cost_usd=cap),
    )
    stack.run_id = handle["run_id"]
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)
    return handle["job_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_cap", [1, None], ids=["capped-caller", "uncapped-caller"])
@pytest.mark.parametrize("action", ["collect", "wait"])
async def test_managed_workflow_delivers_binding_budget_stop(
    stack: WorkflowStack,
    caller_cap: float | None,
    action: str,
) -> None:
    """The default Matrix managed job delivers the actual cutoff and the receiving lead's headroom."""
    model = stack.child_script(_turn(0.10))
    budget = RunCostBudget(caller_cap) if caller_cap is not None else None
    with run_cost_budget_scope(budget):
        job_id = await _managed_budget_run(stack)
        assert await stack.result("@0", "agent", {"prompt": "First"}) == "done"
        await stack.submit("@1", "agent", {"prompt": "Second"})
        await stack.until(lambda: (job := stack.jobs.retained_job(job_id)) is not None and job.status == "interrupted")
        if action == "wait":
            with pytest.raises(CallFailed) as stopped:
                await stack.call("job", action="wait", job_id=job_id)
            report = json.loads(str(stopped.value))
        else:
            report = json.loads((await stack.call("job", action="collect")).split("\n", 1)[1])

    assert len(model.requests) == 1
    assert report["status"] == "interrupted"
    assert report["runtime"]["stop_reason"] == "cost_limit"
    facts = report["budget_stopped"]
    assert facts["limiting_scope"] == "explicit_cap"
    assert (facts["binding_spend_usd"], facts["binding_cap_usd"], facts["binding_remaining_usd"]) == (0.10, 0.10, 0)
    assert facts["child_remaining_usd"] == (pytest.approx(0.65) if budget is not None else None)
    assert facts["can_admit_children"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["collect", "wait", "inline"])
async def test_uncapped_workflow_delivers_node_only_budget_stop(stack: WorkflowStack, action: str) -> None:
    """An uncapped Matrix caller receives the node's cap even when no workflow ledger is bound."""
    model = stack.child_script(calls(tool_call("text", "inspect", size=1), metrics=_usd(0.092)), _turn(0.005))
    waiting = None
    async with asyncio.TaskGroup() as tasks:
        if action == "inline":
            waiting = tasks.create_task(
                stack.call("workflow_write", depth=1, action="start", source="def main(args): return 1"),
            )
            await stack.until(lambda: any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs()))
            (run,) = stack.store.list_runs()
            stack.run_id, job_id = run.run_id, run.job_id
            assert job_id is None
        else:
            job_id = await _managed_budget_run(stack, cap=None)
        assert lookup_workflow_budget_binding(stack.run_id) is None
        assert await stack.result("@0", "agent", {"prompt": "Summarize", "max_cost_usd": 0.10}) == "done"
        await stack.finish_attempt(result="Report")

    if waiting is not None:
        report = json.loads(waiting.result())
    else:
        assert job_id is not None
        await stack.until(lambda: (job := stack.jobs.retained_job(job_id)) is not None and job.status == "completed")
        result = await stack.call("job", action=action, **({"job_id": job_id} if action == "wait" else {}))
        report = json.loads(result.split("\n", 1)[1] if action == "collect" else result)

    assert not model.requests[-1].tools
    assert report["report"] == "Report"
    assert "stop_reason" not in report["runtime"]
    assert report["nodes"][0]["stop_reason"] == "cost_limit"
    facts = report["budget_stopped"]
    assert facts["limiting_scope"] == "explicit_cap"
    assert (facts["binding_spend_usd"], facts["binding_cap_usd"], facts["binding_remaining_usd"]) == pytest.approx(
        (0.092, 0.10, 0.008),
    )
    assert facts["child_remaining_usd"] is None
    assert facts["can_admit_children"] is True
    binding = {
        "limiting_scope",
        "binding_spend_usd",
        "binding_cap_usd",
        "binding_remaining_usd",
        "explicit_spend_usd",
        "explicit_cap_usd",
        "explicit_remaining_usd",
    }
    assert facts.keys() == binding | {"child_remaining_usd", "can_admit_children"}
    saved = {key: facts[key] for key in binding}
    assert stack.store.get_run(stack.run_id).budget_stop == saved
    read = json.loads(await stack.call("workflow_read", action="get", run_id=stack.run_id))
    assert read["budget_stopped"] == saved


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "state", "kind", "message"),
    [
        ("budget-wrap-up", "indeterminate", "indeterminate", "cost-limited agent's final answer"),
        ("node-cap", "failed", "schema", "cost-limited agent's final answer"),
        ("normal-node-cap", "failed", "schema", "cost-limited agent's final answer"),
        ("workflow-cap", "cancelled", "cancelled", "Stopped at the cost limit ($0.10 of $0.10)."),
    ],
)
async def test_budget_stopped_schema_cutoff_still_reports_partial_diagnostic(
    stack: WorkflowStack,
    case: str,
    state: str,
    kind: str,
    message: str,
) -> None:
    """The node cannot correct a budget-limited answer, but its caller can see the labeled draft."""
    workflow_cap = case == "workflow-cap"
    wrap_up = case == "budget-wrap-up"
    await stack.start(max_cost_usd=0.10 if workflow_cap else None)
    fragment = '{"findings":'
    *steps, completed = answer(fragment, metrics=None if wrap_up else _usd(0.10))
    assert isinstance(completed, TurnCompleted)
    prior = [calls(tool_call("text", "inspect", size=1), metrics=_usd(0.092))] if wrap_up else []
    cutoff = completed if case == "normal-node-cap" else replace(completed, stop_reason="output_limit")
    model = stack.child_script(*prior, [*steps, cutoff])
    request: dict[str, object] = {"prompt": "Review", "schema": {"type": "object", "required": ["findings"]}}
    if not workflow_cap:
        request["max_cost_usd"] = 0.10
    with pytest.raises(NodeFailed) as failed:
        await stack.result("@0", "agent", request)
    assert failed.value.kind == kind
    assert failed.value.receipt.state == state
    assert failed.value.receipt.result is None
    assert message in str(failed.value)
    assert f"Partial text (not a final answer):\n{fragment}" in str(failed.value)
    assert len(model.requests) == (2 if wrap_up else 1)
    if not wrap_up:
        assert not delegation_child(stack.node_job("@0")).budget_stopped
        stop = stack.store.get_run(stack.run_id).budget_stop
        assert stop is not None
        assert stop["binding_spend_usd"] == pytest.approx(0.10)
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert node.result is None
    detail = json.loads(
        await stack.call("workflow_read", action="node", run_id=stack.run_id, node_id=failed.value.receipt.id),
    )
    assert detail["runtime"]["stop_reason"] == "cost_limit"


@pytest.mark.asyncio
@pytest.mark.parametrize("wrap_up", [False, True], ids=["last-correction", "budget-wrap-up"])
async def test_terminal_schema_failure_labels_invalid_completed_answer(stack: WorkflowStack, *, wrap_up: bool) -> None:
    """A complete model turn can still be only a draft when its requested schema rejects it."""
    await stack.start()
    draft = "Unstructured findings"
    prior = (
        [calls(tool_call("text", "inspect", size=1), metrics=_usd(0.092))]
        if wrap_up
        else [answer(draft)] * (SCHEMA_TURNS - 1)
    )
    model = stack.child_script(*prior, answer(draft))
    request: dict[str, object] = {"prompt": "Review", "schema": {"type": "object"}}
    if wrap_up:
        request["max_cost_usd"] = 0.10
    with pytest.raises(NodeFailed) as failed:
        await stack.result("@0", "agent", request)
    assert f"Partial text (not a final answer):\n{draft}" in str(failed.value)
    assert failed.value.receipt.result is None
    assert len(model.requests) == (2 if wrap_up else SCHEMA_TURNS)


@pytest.mark.asyncio
async def test_continued_node_binds_budget_before_managed_workflow_replay(stack: WorkflowStack) -> None:
    """The agent job continues first, but cannot run without its recovered workflow cap."""
    stack.continues = lambda job: job.kind in ("workflow", "delegation")
    args = {"prompt": "Summarize"}
    original = stack.child_script(
        calls(tool_call("text", "first", size=1), metrics=_usd(0.80)),
        [Await(asyncio.Event().wait), *answer("Never")],
    )
    job_id = await _managed_budget_run(stack, cap=1.00)
    await stack.submit("@0", "agent", args)
    await stack.until(lambda: len(original.requests) == 2)
    node_job_id = stack.node_job("@0").job_id
    await stack.restart()

    async def check_binding() -> None:
        binding = lookup_workflow_budget_binding(stack.run_id)
        assert binding is not None
        assert binding.budget.total_spend_usd == pytest.approx(0.80)

    model = stack.child_script(
        [Await(check_binding), *calls(tool_call("text", "inspect", size=1), metrics=_usd(0.182))],
        _turn(0.005),
    )
    await stack.next_primary()
    assert await stack.result("@0", "agent", args) == "done"
    assert stack.node_job("@0").job_id == node_job_id
    assert len(model.requests) == 2
    assert not model.requests[-1].tools
    await stack.finish_attempt(result="Recovered report")
    report = json.loads(await stack.call("job", action="wait", job_id=job_id))
    assert report["report"] == "Recovered report"
    assert report["budget_stopped"]["binding_spend_usd"] == pytest.approx(0.982)
    assert report["budget_stopped"]["binding_cap_usd"] == pytest.approx(1.00)


@pytest.mark.asyncio
async def test_reply_start_replay_outlasts_a_busy_budget_checkpoint(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A busy read delays the attempt without losing the reply that owns it."""
    stack.continues = lambda job: job.kind == "delegation"
    owner = "turn:reply:delivery"
    limits = WorkflowLimits()
    arguments = {"source": "def main(args): return 1", "max_cost_usd": 1.0}

    async def reserve() -> WorkflowRun:
        return await reserve_workflow(limits, stack.engine, stack.context, owner, arguments)

    run = await reserve()
    stack.run_id = run.run_id
    await stack.engine.launch(run.run_id, stack.context, limits, owner=owner)
    model = stack.child_script(
        calls(tool_call("text", "checkpoint", size=1), metrics=_usd(0.6)),
        [Await(asyncio.Event().wait), *answer("Never")],
    )
    request = {"prompt": "Continue under the reply's budget"}
    await stack.submit("@0", "agent", request)
    await stack.until(lambda: len(model.requests) == 2)
    await stack.restart()
    assert await stack.maintain(reply_open=AsyncMock(return_value=True)) == []
    assert stack.store.get_run(run.run_id).state is WorkflowRunState.STARTING

    busy = True

    def probe(config: Config, paths: RuntimePaths, identity: ToolExecutionIdentity) -> ConversationStore | None:
        nonlocal busy
        assert stack.engine.attended(owner)
        if busy:
            busy = False
            msg = "database is locked"
            raise sqlite3.OperationalError(msg)
        return probe_child_storage(config, paths, identity)

    monkeypatch.setattr(child_recovery, "probe_child_storage", probe)
    stack.child_script(answer("continued", _usd(0.1)))
    reply = asyncio.create_task(stack.engine.attend(owner, reserve, stack.context, limits))
    try:
        await stack.until(lambda: reply.done() or stack.store.get_run(run.run_id).attempt == 2)
        assert not busy
        assert not reply.done()
        assert stack.engine.attended(owner)
        binding = lookup_workflow_budget_binding(run.run_id)
        assert binding is not None
        assert binding.budget.total_spend_usd == pytest.approx(0.6)
        await stack.continue_agents()
        assert await stack.result("@0", "agent", request) == "continued"
        await stack.finish_attempt("Recovered report")
        assert (await reply).result == "Recovered report"
    finally:
        if not reply.done():
            reply.cancel()
        with suppress(asyncio.CancelledError):
            await reply


@pytest.mark.asyncio
async def test_recovery_replays_capped_workflow_when_dispatched_job_is_gone(stack: WorkflowStack) -> None:
    """Only an unready runtime delays the rebuild; missing dispatched work stays indeterminate."""
    run = await stack.start(max_cost_usd=1.0)
    stack.child_script(
        calls(tool_call("append", "write", line="once"), metrics=_usd(0.6)),
        [Await(asyncio.Event().wait), *answer("Never")],
    )
    request = {"prompt": "Write once"}
    await stack.submit("@0", "agent", request)
    await stack.until(lambda: stack.counting_tool.lines == ["once"])
    job_id = stack.node_job("@0").job_id
    await stack.kill()
    expired = await stack.jobs.expire_ended(
        now=datetime.now(UTC) + timedelta(days=31),
        source_finished=AsyncMock(return_value=True),
    )
    assert [job.job_id for job in expired] == [job_id]

    runtime = stack.engine.agents
    stack.engine.agents = lambda: None
    assert await stack.recover() == []
    assert lookup_workflow_budget_binding(run.run_id) is None

    stack.engine.agents = runtime
    assert await stack.maintain() == [run.run_id]
    binding = lookup_workflow_budget_binding(run.run_id)
    assert binding is not None
    assert binding.budget.meter_snapshot().partial
    with pytest.raises(NodeFailed, match="job record is no longer retained") as stopped:
        await stack.result("@0", "agent", request)
    assert stopped.value.kind == "indeterminate"
    assert stack.counting_tool.lines == ["once"]
    assert stack.tree_usage_entries() == [{"cost_usd": None, "cost_unknown": True, "cost_unreadable": True}]


@pytest.mark.asyncio
async def test_recovered_continuation_refuses_at_durable_cap_after_runtime_is_ready(stack: WorkflowStack) -> None:
    """Waiting for startup can't turn an exhausted cap into an uncapped continuation."""
    stack.continues = lambda job: job.kind == "delegation"
    run = await stack.start(max_cost_usd=1.0)
    model = stack.child_script(
        calls(tool_call("text", "checkpoint", size=1), metrics=_usd(0)),
        [Await(asyncio.Event().wait), *answer("Never")],
    )
    await stack.submit("@0", "agent", {"prompt": "Do not continue"})
    await stack.until(lambda: len(model.requests) == 2)
    stack.store.add_usage(run.run_id, "@1", 1, 1, run.attempt, {"cost_usd": 1.2})
    await stack.kill()
    runtime = stack.engine.agents
    stack.engine.agents = lambda: None
    forbidden = stack.child_script(answer("must not run"))
    await stack.continue_agents()
    assert stack.jobs.awaiting_continuation()
    assert lookup_workflow_budget_binding(run.run_id) is None

    stack.engine.agents = runtime
    await stack.continue_agents()
    assert not stack.jobs.awaiting_continuation()
    assert not forbidden.requests
    stop = stack.store.get_run(run.run_id).budget_stop
    assert stop is not None
    assert stop["limiting_scope"] == "explicit_cap"
    assert (stop["binding_spend_usd"], stop["binding_cap_usd"]) == pytest.approx((1.20, 1.00))


@pytest.mark.asyncio
async def test_settlement_counts_inline_resume_and_reclaimed_receipt_once(stack: WorkflowStack) -> None:
    """An inline resume's live spend is already charged; a reclaimed receipt is not."""
    previous_owner = "inline:older-call"
    independent = await stack.start("def main(args): return 1", owner=previous_owner)
    stack.store.add_usage(independent.run_id, "@1", 1, 1, independent.attempt, {"cost_usd": 0.10})
    await stack.finish_attempt(result="previous report")

    outer = await stack.start(max_cost_usd=1.0)
    # Deliver the earlier invocation's receipt as if its caller reclaimed it, without a live scope for that ID.
    reclaim = partial(
        receive_workflow_attempt_cost,
        stack.store,
        independent,
        nested=False,
        receipt_id=f"{independent.budget_scope_key}:{previous_owner}",
    )
    resume = tool_call("workflow_write", "resume", action="resume", run_id=independent.run_id)
    stack.child_script(calls(resume, metrics=_usd(0.05)), _turn(0.45), [Await(reclaim), *_turn(0.10)], _turn(0.30))
    receipt = await stack.submit("@0", "agent", {"prompt": "Resume the independent workflow"})
    await stack.until(lambda: stack.store.get_run(independent.run_id).attempt == 2)
    stack.run_id = independent.run_id
    assert await stack.result("@0", "agent", {"prompt": "Work in the resumed attempt"}) == "done"
    await stack.finish_attempt(result="resumed report")

    stack.run_id = outer.run_id
    assert (await stack.settled(receipt)).result == "done"
    assert run_usage(stack.store, outer.run_id)["cost_usd"] == pytest.approx(0.70)
    binding = lookup_workflow_budget_binding(outer.run_id)
    assert binding is not None
    assert binding.budget.total_spend_usd == pytest.approx(0.70)
    assert await stack.result("@1", "agent", {"prompt": "Use the remaining budget"}) == "done"


@pytest.mark.asyncio
async def test_recovered_continuation_settles_without_rebilling_checkpoint(stack: WorkflowStack) -> None:
    """Settling a continued turn keeps the old charge once and leaves headroom for the next node."""
    stack.continues = lambda job: job.kind == "delegation"
    run = await stack.start(max_cost_usd=1.0)
    model = stack.child_script(
        calls(tool_call("text", "checkpoint", size=1), metrics=_usd(0.60)),
        [Await(asyncio.Event().wait), *answer("Never")],
    )
    request = {"prompt": "Continue after restart"}
    await stack.submit("@0", "agent", request)
    await stack.until(lambda: len(model.requests) == 2)
    await stack.kill()

    stack.child_script(answer("continued", _usd(0.10)))
    await stack.continue_agents()
    binding = lookup_workflow_budget_binding(run.run_id)
    assert binding is not None
    assert await stack.recover() == [run.run_id]
    assert await stack.result("@0", "agent", request) == "continued"
    assert run_usage(stack.store, run.run_id)["cost_usd"] == pytest.approx(0.70)
    assert binding.budget.total_spend_usd == pytest.approx(0.70)

    stack.child_script(answer("used the headroom", _usd(0.30)))
    assert await stack.result("@1", "agent", {"prompt": "Use the remaining budget"}) == "used the headroom"


@pytest.mark.parametrize("sibling", ["live", "ended", "posted", "unreadable", "busy"])
@pytest.mark.asyncio
async def test_recovery_accounts_for_sibling_checkpoints(  # noqa: C901, PLR0915 - one restart flow across storage states
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    sibling: str,
) -> None:
    """An ended job still counts until posting; once posted its cost is already in the floor."""
    stack.continues = lambda job: job.kind == "delegation"
    run = await stack.start(max_cost_usd=1.4 if sibling == "posted" else 1.0)
    hold = [Await(asyncio.Event().wait), *answer("Never")]
    model = stack.child_script(calls(tool_call("text", "checkpoint", size=1), metrics=_usd(0.6)), hold)
    request = {"prompt": "Continue only if affordable"}
    sibling_request = {"prompt": "Sibling", "agent": "helper"}
    await stack.submit("@0", "agent", request)
    await stack.until(lambda: len(model.requests) == 2)
    with monkeypatch.context() as patch:
        if sibling == "live":
            stack.counting_tool.after_effect = asyncio.Event().wait
            stack.child_script(calls(tool_call("append", "sibling", line="live"), metrics=_usd(0.6)), agent="helper")
        else:
            # Stop between job termination and node settlement, with or without the durable usage posting.
            patch.setattr(stack.engine, "settle_node", _hold_node_settlement)
            if sibling != "posted":
                patch.setattr(agent_nodes, "write_turn_usage", _hold_node_settlement)
            stack.child_script(answer("already ended", _usd(0.6)), agent="helper")
        await stack.submit("@1", "agent", sibling_request)
        if sibling == "live":
            await stack.until(lambda: stack.counting_tool.lines == ["live"])
        else:
            await stack.until(lambda: stack.node_job("@1").status == "completed")
        if sibling == "posted":
            await stack.until(lambda: stack.store.usage_summary(run.run_id).totals["cost_usd"] == 0.6)
        session = delegation_child(stack.node_job("@1")).session_id
        await stack.kill()

    error = sqlite3.OperationalError("database is locked") if sibling == "busy" else sqlite3.DatabaseError("unreadable")

    def interrupted_probe(
        config: Config,
        paths: RuntimePaths,
        identity: ToolExecutionIdentity,
    ) -> ConversationStore | None:
        if identity.session_id == session:
            raise error
        return probe_child_storage(config, paths, identity)

    continued = stack.child_script(answer("continuation", _usd(0.10)))
    with monkeypatch.context() as patch:
        if sibling in ("unreadable", "busy"):
            patch.setattr(child_recovery, "probe_child_storage", interrupted_probe)
        await stack.continue_agents()
        if sibling == "busy":
            assert stack.jobs.awaiting_continuation()
            assert lookup_workflow_budget_binding(run.run_id) is None
    if sibling == "busy":
        await stack.continue_agents()
    binding = lookup_workflow_budget_binding(run.run_id)
    assert binding is not None
    if sibling == "posted":
        await stack.until(lambda: stack.node_job("@0").status == "completed")
        assert len(continued.requests) == 1
        assert binding.budget.total_spend_usd == pytest.approx(1.30)
        assert await stack.recover() == [run.run_id]
        assert await stack.result("@0", "agent", request) == "continuation"
        assert await stack.result("@1", "agent", sibling_request) == "already ended"
        assert run_usage(stack.store, run.run_id)["cost_usd"] == pytest.approx(1.30)
        assert binding.budget.total_spend_usd == pytest.approx(1.30)
    else:
        assert not continued.requests
        assert binding.budget.total_spend_usd == pytest.approx(1.20)
        stop = stack.store.get_run(run.run_id).budget_stop
        assert stop is not None
        assert (stop["binding_spend_usd"], stop["binding_cap_usd"]) == pytest.approx((1.20, 1.00))
        if sibling == "unreadable":
            assert binding.budget.meter_snapshot().partial


async def _hold_node_settlement(*_args: object, **_kwargs: object) -> None:
    await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_budget_recovery_retries_when_a_sibling_settles_during_rebuild(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admission must discard the old floor and count a concurrently posted charge exactly once."""
    run = await stack.start(max_cost_usd=1.0)
    release = asyncio.Event()
    model = stack.child_script([Await(release.wait), *_turn(0.60)])
    receipt = await stack.submit("@0", "agent", {"prompt": "Work that settles during recovery"})
    await stack.until(lambda: len(model.requests) == 1)
    sibling = stack.store.get_node(run.run_id, "@0")
    assert sibling is not None
    stack.engine.unbind_run_budget(run.run_id)
    new_node = replace(sibling, key="@1", idx=1, handle=None)
    admit = partial(stack.engine.admit_node_turn, run.run_id, new_node.key, new_node.generation, new_node=new_node)
    checkpoints = agent_nodes.AgentRuntime.budget_checkpoints

    async def settle_after_read(
        runtime: agent_nodes.AgentRuntime,
        node: WorkflowNode,
        summary: UsageSummary,
    ) -> list[BudgetCheckpoint] | None:
        retained = await checkpoints(runtime, node, summary)
        release.set()
        assert (await stack.settled(receipt)).state == "completed"
        return retained

    with monkeypatch.context() as patch:
        patch.setattr(agent_nodes.AgentRuntime, "budget_checkpoints", settle_after_read)
        with pytest.raises(DelegationPendingError, match="workflow moved while recovering its budget"):
            await admit()
    assert lookup_workflow_budget_binding(run.run_id) is None
    admitted = await admit()
    assert isinstance(admitted, NodeAdmission)
    assert admitted.budget is not None
    assert admitted.budget.child_admission_limit(admitted.parent) == BudgetLimit("explicit_cap", 0.60, 1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("posting", ["missing-row", "unreadable-store", "released-inclusive", "released-now-readable"])
async def test_recovery_does_not_rebill_receipts_in_posted_snapshot(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    posting: str,
) -> None:
    """Rebuilding a capped workflow counts a posted unreadable turn and its receipts only once."""
    run = await stack.start(max_cost_usd=0.8)
    stack.child_script(answer("helped", _usd(0.35)), agent="helper")
    stack.child_script(
        calls(tool_call("run_subagent", "help", task="Help", agent_name="helper"), metrics=_usd(0.10)),
        answer("done", _usd(0.15)),
    )
    request = {"prompt": "Delegate and report"}

    async def read_unavailable(*_args: object, **_kwargs: object) -> Decoded[None]:
        if posting == "unreadable-store":
            msg = "Unreadable child turn"
            raise OSError(msg)
        return Decoded(None)

    with monkeypatch.context() as patch:
        patch.setattr(agent_nodes, "read_child_evidence", read_unavailable)
        patch.setattr(stack.engine, "settle_node", _hold_node_settlement)
        if posting.startswith("released-"):
            patch.setattr(agent_nodes, "write_turn_usage", _hold_node_settlement)
        await stack.submit("@0", "agent", request)
        if posting.startswith("released-"):
            await stack.until(lambda: stack.node_job("@0").status == "completed")
            # v2026.12.371 posted the inclusive snapshot under the numbered turn alone.
            stack.store.add_usage(run.run_id, "@0", 1, 1, run.attempt, {"cost_usd": 0.60, "cost_unknown": True})
        await stack.until(lambda: run_usage(stack.store, run.run_id)["cost_usd"] == pytest.approx(0.60))
        child = delegation_child(stack.node_job("@0"))
        assert child.subagents_cost_usd == pytest.approx(0.35)
        await stack.restart()

    def probe(config: Config, paths: RuntimePaths, identity: ToolExecutionIdentity) -> ConversationStore | None:
        return None if identity.session_id == child.session_id else probe_child_storage(config, paths, identity)

    if posting != "released-now-readable":
        monkeypatch.setattr(child_recovery, "probe_child_storage", probe)
    assert await stack.recover() == [run.run_id]
    binding = lookup_workflow_budget_binding(run.run_id)
    assert binding is not None
    assert binding.budget.total_spend_usd == pytest.approx(0.60)
    assert binding.budget.meter_snapshot().partial
    await stack.settled(await stack.submit("@0", "agent", request))
    assert run_usage(stack.store, run.run_id)["cost_usd"] == pytest.approx(0.60)
    stack.child_script(answer("sibling continued", _usd(0.10)))
    assert await stack.result("@1", "agent", {"prompt": "Sibling"}) == "sibling continued"
    assert run_usage(stack.store, run.run_id)["cost_usd"] == pytest.approx(0.70)


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True], ids=["lead", "child-scope"])
async def test_managed_workflow_retains_decision_facts_across_restart(stack: WorkflowStack, *, scoped: bool) -> None:
    """A saved node wrap-up, not the eventual subtotal, explains the cost stop after a managed run replays."""
    stack.continues = lambda job: job.kind == "workflow"
    stack.child_script(calls(tool_call("text", "inspect", size=1), metrics=_usd(0.092)), _turn(0.005))
    with run_cost_budget_scope(RunCostBudget(2)):
        job_id = await _managed_budget_run(stack)
        assert await stack.result("@0", "agent", {"prompt": "Summarize"}) == "done"
    assert run_usage(stack.store, stack.run_id)["cost_usd"] == pytest.approx(0.097)

    await stack.restart()
    await stack.next_primary()
    assert await stack.result("@0", "agent", {"prompt": "Summarize"}) == "done"
    await stack.finish_attempt(result="Recovered report")
    await stack.until(lambda: (job := stack.jobs.retained_job(job_id)) is not None and job.status == "completed")

    receiver = RunCostBudget(1)
    receiver.record_spend("other-work", 0.20, is_child=True)
    scope = None
    async with AsyncExitStack() as contexts:
        contexts.enter_context(run_cost_budget_scope(receiver))
        if scoped:
            config, paths, owner = stack.context.config, stack.context.runtime_paths, stack.context.execution_identity
            child = prepare_child_turn(
                "watcher",
                "watcher",
                "Collect report",
                owner=owner,
                config=config,
                runtime_paths=paths,
                depth=0,
                budget_monitor=None,
                model=None,
                agent_mode="standard",
                previous=None,
                persona=None,
                max_cost_usd=0.15,
            )
            await start_child_turn(
                child,
                parent_run_id=None,
                config=config,
                runtime_paths=paths,
                caller_execution_identity=owner,
            )
            await contexts.enter_async_context(child_run_context(child, config=config, runtime_paths=paths))
            scope = child.delegation_id
            receiver.record_spend(scope, 0.06, is_child=True)
        report = json.loads(await stack.call("job", action="wait", job_id=job_id))
    assert report["report"] == "Recovered report"
    assert "stop_reason" not in report["runtime"]
    assert report["nodes"][0]["stop_reason"] == "cost_limit"
    facts = report["budget_stopped"]
    assert facts["limiting_scope"] == "explicit_cap"
    assert (facts["binding_spend_usd"], facts["binding_cap_usd"], facts["binding_remaining_usd"]) == pytest.approx(
        (0.092, 0.10, 0.008),
    )
    spent = 0.357 if scoped else 0.297
    assert facts["run_spend_usd"] == facts["child_spend_usd"] == pytest.approx(spent)
    assert (facts["run_cap_usd"], facts["child_pool_cap_usd"], facts["lead_remaining_usd"]) == (1, 0.75, 0.25)
    headroom = 0 if scoped else 0.453
    assert facts["child_remaining_usd"] == pytest.approx(headroom)
    assert facts["can_admit_children"] is not scoped
    assert receiver.remaining_for_child(scope) == pytest.approx(headroom)


@pytest.mark.asyncio
async def test_node_timeout_during_budget_wrap_up_retains_binding_stop(stack: WorkflowStack) -> None:
    """The node reports why it ended while the workflow retains the budget decision that limited it."""
    wrapping_up = asyncio.Event()

    async def hang_during_wrap_up() -> None:
        wrapping_up.set()
        await asyncio.Event().wait()

    model = stack.child_script(
        calls(tool_call("text", "inspect", size=1), metrics=_usd(0.092)),
        [Await(hang_during_wrap_up), *_turn(0.005)],
    )
    await _managed_budget_run(stack)
    receipt = await stack.submit("@0", "agent", {"prompt": "Summarize"})
    await asyncio.wait_for(wrapping_up.wait(), SETTLE_TIMEOUT_SECONDS)
    assert not model.requests[-1].tools
    await stack.jobs.request_cancel(
        stack.node_job("@0").job_id,
        adapter_patch={agent_nodes._WORKFLOW_TIMED_OUT_KEY: True},
    )
    settled = await stack.settled(receipt)
    child = delegation_child(stack.node_job("@0"))
    assert child.budget_stopped
    assert child.budget_status is not None
    assert settled.error is not None
    assert settled.error["cause"] == "timeout"
    detail = json.loads(await stack.call("workflow_read", action="node", run_id=stack.run_id, node_id=receipt.id))
    assert detail["runtime"]["stop_reason"] == "timeout"
    assert stack.store.get_run(stack.run_id).budget_stop == BudgetLimit("explicit_cap", 0.092, 0.10).facts()


@pytest.mark.asyncio
async def test_node_budget_stop_does_not_replace_script_failure_or_carry_into_resumed_run(stack: WorkflowStack) -> None:
    """A node's cost limit explains that node, not an unrelated script failure or a later cached run."""
    model = stack.child_script(calls(tool_call("text", "inspect", size=1), metrics=_usd(0.092)), _turn(0.005))
    await _managed_budget_run(stack, cap=None)
    request = {"prompt": "Summarize", "max_cost_usd": 0.10}
    assert await stack.result("@0", "agent", request) == "done"
    await stack.finish_attempt(error="ValueError: bad report")
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.FAILED)

    failed = json.loads(await stack.call("workflow_read", action="get", run_id=stack.run_id, nodes="all"))
    assert failed["runtime"]["status"] == "failed"
    assert failed["runtime"]["stop_reason"] == "ValueError: bad report"
    assert failed["budget_stopped"]["binding_cap_usd"] == 0.10
    assert failed["nodes"][0]["runtime"]["stop_reason"] == "cost_limit"

    await stack.resume(stack.run_id)
    cached = await stack.submit("@0", "agent", request)
    assert (cached.cached, cached.result, cached.stop_reason) == (True, "done", "cost_limit")
    await stack.finish_attempt(result="Recovered report")
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.COMPLETED)

    resumed = json.loads(await stack.call("workflow_read", action="get", run_id=stack.run_id, nodes="all"))
    assert resumed["runtime"]["status"] == "completed"
    assert "stop_reason" not in resumed["runtime"]
    assert "budget_stopped" not in resumed
    assert resumed["nodes"][0]["runtime"]["stop_reason"] == "cost_limit"
    assert len(model.requests) == 2


@pytest.mark.asyncio
async def test_managed_workflow_recovers_cutoff_before_its_job_saves_a_result(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A terminal cutoff and its facts commit together, before the job envelope exists."""
    stack.continues = lambda job: job.kind == "workflow"
    stack.child_script(_turn(0.10))
    entered, delivery = asyncio.Event(), stack.engine.delivery

    async def lose_first_delivery(run: WorkflowRun) -> str:
        if not entered.is_set():
            entered.set()
            await asyncio.Event().wait()
        return await delivery(run)

    monkeypatch.setattr(stack.engine, "delivery", lose_first_delivery)
    job_id = await _managed_budget_run(stack)
    assert await stack.result("@0", "agent", {"prompt": "First"}) == "done"
    await stack.submit("@1", "agent", {"prompt": "Over budget"})
    await asyncio.wait_for(entered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED

    await stack.kill()
    await stack.next_primary()
    with run_cost_budget_scope(RunCostBudget(1)), pytest.raises(CallFailed) as stopped:
        await stack.call("job", action="wait", job_id=job_id)
    report = json.loads(str(stopped.value))
    assert report["runtime"]["stop_reason"] == "cost_limit"
    facts = report["budget_stopped"]
    assert facts["limiting_scope"] == "explicit_cap"
    assert (facts["binding_spend_usd"], facts["binding_cap_usd"], facts["binding_remaining_usd"]) == (0.10, 0.10, 0)
    assert facts["child_remaining_usd"] == pytest.approx(0.65)
    assert facts["can_admit_children"] is True


@pytest.mark.asyncio
async def test_managed_workflow_at_cap_can_finish_without_a_budget_stop(stack: WorkflowStack) -> None:
    """Reaching the cap is not itself a decision to stop if the script can finish cleanly."""
    stack.child_script(_turn(0.10))
    job_id = await _managed_budget_run(stack)
    assert await stack.result("@0", "agent", {"prompt": "Only request"}) == "done"
    await stack.finish_attempt(result="Finished")
    report = json.loads(await stack.call("job", action="wait", job_id=job_id))

    assert report["report"] == "Finished"
    assert report["runtime"]["cost_usd"] == pytest.approx(0.10)
    assert "budget_stopped" not in report
    assert "stop_reason" not in report["runtime"]


@pytest.mark.asyncio
async def test_inline_workflow_reports_branch_share_at_wrap_up(stack: WorkflowStack) -> None:
    """The original share and spend survive sibling detachment and are distinct from caller headroom."""
    first, sibling = asyncio.Event(), asyncio.Event()
    model = stack.child_script(
        [Await(first.wait), *calls(tool_call("text", "inspect", size=1), metrics=_usd(1.6))],
        [Await(sibling.wait), *answer("Sibling")],
        answer("Wrapped"),
    )
    budget = RunCostBudget(4)
    async with asyncio.TaskGroup() as tasks:
        with run_cost_budget_scope(budget):
            tool_result = tasks.create_task(
                stack.call("workflow_write", depth=1, action="start", source="def main(args): return 1"),
            )
        await stack.until(
            lambda: tool_result.done() or any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs()),
        )
        (run,) = stack.store.list_runs()
        stack.run_id = run.run_id
        assert await _agent(stack, 0) == "running"
        await stack.until(lambda: len(model.requests) == 1)
        assert await _agent(stack, 1) == "running"
        await stack.until(lambda: len(model.requests) == 2)
        first.set()
        await _settled(stack, "@0")
        assert len(model.requests) == 3
        assert not model.requests[-1].tools
        sibling.set()
        await _settled(stack, "@1")
        await stack.finish_attempt(result="Finished")

    report = json.loads(tool_result.result())
    assert report["status"] == "completed"
    facts = report["budget_stopped"]
    assert facts["limiting_scope"] == "branch_share"
    assert (facts["binding_spend_usd"], facts["binding_cap_usd"], facts["binding_remaining_usd"]) == (1.6, 1.5, 0)
    assert facts["child_remaining_usd"] == pytest.approx(1.40)
    assert facts["can_admit_children"] is True


@pytest.mark.asyncio
async def test_workflow_admission_refusal_supersedes_an_earlier_node_wrap_up(stack: WorkflowStack) -> None:
    """Report the exhausted child pool that refused the next call, not the first node's explicit cap."""
    model = stack.child_script(
        calls(tool_call("text", "inspect", size=1), metrics=_usd(0.092)),
        _turn(0.003),
        _turn(0.455),
    )
    budget = RunCostBudget(1)
    async with asyncio.TaskGroup() as tasks:
        with run_cost_budget_scope(budget):
            tool_result = tasks.create_task(
                stack.call("workflow_write", depth=1, action="start", source="def main(args): return 1"),
            )
        await stack.until(
            lambda: tool_result.done() or any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs()),
        )
        (run,) = stack.store.list_runs()
        stack.run_id = run.run_id
        assert await stack.result("@0", "agent", {"prompt": "First", "max_cost_usd": 0.10}) == "done"
        assert delegation_child(stack.node_job("@0")).budget_stopped
        # Other work in the caller consumes part of the shared pool, not this workflow's explicit cap.
        budget.record_spend("another-child", 0.20, is_child=True)
        assert await stack.result("@1", "agent", {"prompt": "Second"}) == "done"
        with pytest.raises(NodeFailed) as refused:
            await stack.result("@2", "agent", {"prompt": "Third"})
        assert refused.value.kind == "refused"
        detail = json.loads(
            await stack.call(
                "workflow_read",
                action="node",
                run_id=stack.run_id,
                node_id=refused.value.receipt.id,
            ),
        )
        assert detail["runtime"]["stop_reason"] == "cost_limit"
        await stack.finish_attempt(error=str(refused.value))

    assert len(model.requests) == 3
    facts = json.loads(tool_result.result())["budget_stopped"]
    assert facts["limiting_scope"] == "child_pool"
    assert facts["child_spend_usd"] == pytest.approx(0.75)
    assert facts["binding_spend_usd"] == pytest.approx(0.75)
    assert (facts["binding_cap_usd"], facts["binding_remaining_usd"]) == (0.75, 0)
    assert facts["child_remaining_usd"] == 0
    assert facts["can_admit_children"] is False
    assert not {"explicit_cap_usd", "explicit_spend_usd", "explicit_remaining_usd"} & facts.keys()


@pytest.mark.asyncio
async def test_schema_correction_refused_by_child_pool_reports_cost_limit(stack: WorkflowStack) -> None:
    """The caller's shared child pool can deny a correction even below the run's durable spend cap."""
    run = await stack.start(max_cost_usd=1.0)
    budget = RunCostBudget(1)
    stack.engine.unbind_run_budget(run.run_id)
    stack.engine.bind_run_budget(run, budget)
    gate = asyncio.Event()
    draft = "Unstructured findings"
    model = stack.child_script([Await(gate.wait), *answer(draft, _usd(0.10))])
    request = {"prompt": "Review", "schema": {"type": "object"}}
    receipt = await stack.submit("@0", "agent", request)
    await stack.until(lambda: len(model.requests) == 1)
    budget.record_spend("another-child", 0.65, is_child=True)
    gate.set()

    stopped = await stack.settled(receipt)
    assert stopped.error is not None
    assert stopped.error["kind"] == "refused"
    assert f"Partial text (not a final answer):\n{draft}" in str(stopped.error["message"])
    detail = json.loads(await stack.call("workflow_read", action="node", run_id=stack.run_id, node_id=receipt.id))
    assert detail["runtime"]["stop_reason"] == "cost_limit"
    assert len(model.requests) == 1


@pytest.mark.parametrize(
    ("kind", "args"),
    [pytest.param("ask", {"question": "Continue?"}, id="ask"), pytest.param("sleep", {"seconds": 60}, id="sleep")],
)
@pytest.mark.asyncio
async def test_restart_rechecks_a_budget_refused_wait(stack: WorkflowStack, kind: str, args: dict[str, object]) -> None:
    """An old queued call is not an active wait that can be reattached without admission."""
    await stack.start(**_LIMIT)
    tool = tool_args("counter", "append", line="once")
    work = {"prompt": "Go over the cap"}
    stack.counting_tool.after_effect = asyncio.Event().wait
    await stack.submit("@0", "tool", tool)
    await stack.until(lambda: stack.counting_tool.lines == ["once"])
    stack.child_script(_turn(1.2))
    assert await stack.result("@1", "agent", work) == "done"
    assert (await stack.submit("@2", kind, args)).state == "queued"

    await stack.kill()
    assert await stack.recover() == [stack.run_id]

    assert (await stack.submit("@2", kind, args)).state == "queued"
    await stack.maintain()
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)
    run = stack.store.get_run(stack.run_id)
    refused = stack.store.get_node(stack.run_id, "@2")
    assert (run.attempt, run.error) == (2, "Stopped at the cost limit ($1.20 of $1.00).")
    assert refused is not None
    assert (refused.state, refused.handle, refused.waiting_on) == (WorkflowNodeState.CANCELLED, None, None)
    assert stack.counting_tool.lines == ["once"]
    assert _questions(stack) == []


@pytest.mark.asyncio
async def test_kill_drains_cancelled_tool_log_before_removing_storage(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool cancelled during kill cannot write into the directory that kill is deleting."""
    await stack.start()
    stack.counting_tool.after_effect = asyncio.Event().wait
    await stack.submit("@0", "tool", tool_args("counter", "append", line="once"))
    await stack.until(lambda: stack.counting_tool.lines == ["once"])

    tracking = (stack.tmp_path / "storage" / "tracking").resolve()
    tracking.mkdir(exist_ok=True)
    log_path = tracking / "tool_calls.jsonl"
    storage_stat = tracking.parent.stat()
    release_writer, write_finished = threading.Event(), threading.Event()
    writer = tool_calls._TOOL_CALL_WRITER
    write, sync, rmdir = writer._write, writer.sync, os.rmdir

    def gated_write(item: tool_calls._LogItem) -> None:
        if item.path != log_path:
            write(item)
            return
        if release_writer.wait(SETTLE_TIMEOUT_SECONDS):
            try:
                write(item)
            finally:
                write_finished.set()

    def gated_sync(item: tool_calls._DrainItem | tool_calls._StopItem) -> tool_calls._Notices:
        if isinstance(item, tool_calls._DrainItem) and item.close_path == log_path:
            release_writer.set()
        return sync(item)

    def gated_rmdir(path: str | bytes | os.PathLike[str] | os.PathLike[bytes], *, dir_fd: int | None = None) -> None:
        name = os.fsdecode(path)
        is_tracking = dir_fd is None and Path(name).resolve() == tracking
        if dir_fd is not None and name == tracking.name:
            parent = os.fstat(dir_fd)
            is_tracking = (parent.st_dev, parent.st_ino) == (storage_stat.st_dev, storage_stat.st_ino)
        if is_tracking and not release_writer.is_set():
            # Without the drain, let the real write land after rmtree has removed the directory's contents.
            release_writer.set()
            assert write_finished.wait(SETTLE_TIMEOUT_SECONDS), "No tool log write after cancellation"
            assert list(tracking.iterdir()) == [log_path]
        rmdir(path, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(writer, "_write", gated_write)
        patch.setattr(writer, "sync", gated_sync)
        patch.setattr(os, "rmdir", gated_rmdir)
        try:
            await stack.kill()
        finally:
            release_writer.set()

    assert write_finished.is_set(), "Kill did not wait for the cancelled tool's log write"
    assert not log_path.exists(), "The post-snapshot cancellation log survived restore"


@pytest.mark.asyncio
async def test_maintenance_settles_a_cancelled_budget_attempt_as_interrupted(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Maintenance can end the run before the task that stopped its script gets to end it."""
    reconcile = stack.scripts.reconcile_durable
    reconciled = asyncio.Event()

    async def pause_after_reconcile(*, run_id: str) -> ScriptRunRecord:
        attempt = await reconcile(run_id=run_id)
        reconciled.set()
        await asyncio.Event().wait()  # Settlement cancels the engine's stop task.
        return attempt

    await stack.start(**_LIMIT)
    stack.child_script(_turn(1.2))
    assert await stack.result("@0", "agent", {"prompt": "Go over the cap"}) == "done"
    monkeypatch.setattr(stack.scripts, "reconcile_durable", pause_after_reconcile)
    assert await _agent(stack, 1) == "queued"

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await reconciled.wait()
        assert stack.attempt.state is ScriptRunState.CANCELLED
        await stack.maintain()

    done = stack.store.get_run(stack.run_id)
    assert (done.state, done.budget_stop is not None) == (WorkflowRunState.INTERRUPTED, True)
    assert done.error == "Stopped at the cost limit ($1.20 of $1.00)."


@pytest.mark.asyncio
async def test_completed_final_agent_does_not_excuse_a_failed_node_in_the_attempt(stack: WorkflowStack) -> None:
    """A completed last node does not make an unsuccessful drain clean."""
    await stack.start(**_LIMIT)
    stack.child_script(_turn(1.2))
    with pytest.raises(NodeFailed):
        await stack.result("@0", "tool", tool_args("counter", "fail"))
    assert await stack.result("@1", "agent", {"prompt": "Final work"}) == "done"
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)


@pytest.mark.asyncio
async def test_budget_does_not_stop_an_agent_waiting_for_peer_mail(stack: WorkflowStack) -> None:
    """The wait can finish after the cap, but waking up cannot start another paid model request."""
    await stack.start(max_cost_usd=1.0, max_concurrent=1)
    read = calls(tool_call("read_peer_messages", "read", wait_seconds=600))
    model = stack.child_script(read, _turn(1.2), answer("received mail"))
    reader = await stack.submit("@0", "agent", {"prompt": "Wait for mail", "name": "reader"}, meta={"name": "reader"})
    await stack.until(lambda: stack.store.get_node(stack.run_id, "@0").waiting_on == "peer")

    assert await stack.result("@1", "agent", {"prompt": "Go over the cap"}) == "done"
    assert await _agent(stack, 2) == "queued"
    assert _states(stack)["@0"] == "waiting"
    await stack.result("@3", "send", {"to": "reader", "text": "Continue"})

    await stack.settled(reader)
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)
    assert len(model.requests) == 2


@pytest.mark.asyncio
async def test_nested_run_can_report_over_ancestor_cap_but_parent_cannot_start_more_work(stack: WorkflowStack) -> None:
    """The child report settles the parent node; the parent's next agent is refused at its own cap."""
    await stack.start(max_cost_usd=1.0, max_concurrent=1)
    parent = stack.run_id
    model = stack.child_script(_turn(1.2))
    launch = tool_args("workflow", "workflow_write", action="start", source="def main(args): return 'inner'")
    receipt = await stack.submit("@0", "tool", launch)
    await stack.until(lambda: [run.state for run in stack.store.child_runs(parent)] == [WorkflowRunState.RUNNING])
    [child] = stack.store.child_runs(parent)

    stack.run_id = child.run_id
    result = await stack.result("@0", "agent", {"prompt": "Final work"})
    await stack.finish_attempt(result=f"Inner: {result}")
    assert stack.store.get_run(child.run_id).state is WorkflowRunState.COMPLETED

    stack.run_id = parent
    done = await stack.settled(receipt)
    assert (done.state, done.result) == ("completed", "Inner: done")
    assert await _agent(stack, 1) == "queued"
    await stack.until(lambda: stack.store.get_run(parent).state is WorkflowRunState.INTERRUPTED)
    assert len(model.requests) == 1


@pytest.mark.parametrize("child_kind", ["agent", "tool"])
@pytest.mark.asyncio
async def test_parent_budget_waits_for_work_in_a_recovered_nested_run(
    stack: WorkflowStack,
    child_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The child can do work after recovery even before replay reattaches the parent's launch call."""
    await stack.start(**_LIMIT)
    parent = stack.run_id
    launch = tool_args("workflow", "workflow_write", action="start", source="def main(args): return 'inner'")
    await stack.submit("@0", "tool", launch)
    await stack.until(lambda: [run.state for run in stack.store.child_runs(parent)] == [WorkflowRunState.RUNNING])
    [child] = stack.store.child_runs(parent)
    await stack.restart()
    assert frozenset(await stack.recover()) == {parent, child.run_id}

    gate = asyncio.Event()
    stack.run_id = child.run_id
    if child_kind == "agent":
        model = stack.child_script([Await(gate.wait), *_turn()], _turn(1.2))
        receipt = await stack.submit("@0", "agent", {"prompt": "Finish the nested work"})
        await stack.until(lambda: len(model.requests) == 1)
    else:
        stack.child_script(_turn(1.2))
        stack.counting_tool.after_effect = gate.wait
        receipt = await stack.submit("@0", "tool", tool_args("counter", "append", line="once"))
        await stack.until(lambda: stack.counting_tool.lines == ["once"])
    stack.run_id = parent
    parent_places = stack.engine.places_for(stack.store.get_run(parent))
    assert await stack.result("@1", "agent", {"prompt": "Go over the cap"}) == "done"
    await stack.until(lambda: not parent_places.working)
    assert await _agent(stack, 2) == "queued"
    if child_kind == "tool":
        monkeypatch.setattr(stack.engine, "agents", lambda: None)
    # An unclean report must defer the stop, not race with opening the child's gate.
    with pytest.raises(ScriptRuntimeUnavailableError, match="Try again"):
        await stack.finish_attempt(result="partial")
    await stack.maintain()
    assert stack.store.get_run(parent).state is WorkflowRunState.RUNNING

    gate.set()
    stack.run_id = child.run_id
    child_places = stack.engine.places_for(stack.store.get_run(child.run_id))
    done = await stack.settled(receipt)
    if child_kind == "agent":
        assert (done.state, done.result) == ("completed", "done")
        assert stack.node_job("@0").status == "completed"
        cost = "$1.80"
    else:
        assert (done.state, done.result) == ("completed", "appended")
        assert stack.counting_tool.lines == ["once"]
        cost = "$1.20"

    await stack.until(lambda: not child_places.working)
    await stack.maintain()
    await stack.until(lambda: stack.store.get_run(parent).state is WorkflowRunState.INTERRUPTED)
    assert stack.store.get_run(parent).error == f"Stopped at the cost limit ({cost} of $1.00)."


@pytest.mark.asyncio
async def test_cost_limit_lets_running_calls_finish_starts_no_new_node_and_ends_interrupted(
    stack: WorkflowStack,
) -> None:
    """At the limit no queued or new call starts, running ones finish, and the run ends interrupted with the reason."""
    gate = await _over_the_limit(stack)
    model = stack.models["watcher"]

    # One agent still runs: the run keeps going and queued or newly submitted calls do not start.
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING
    assert await _agent(stack, 4) == "queued"
    assert len(model.requests) == 2

    gate.set()
    await _settled(stack, "@0", "@1")
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)

    run = stack.store.get_run(stack.run_id)
    reason = "Stopped at the cost limit ($1.80 of $1.00)."
    assert (run.state, run.error) == (WorkflowRunState.INTERRUPTED, reason)
    assert await stack.engine.delivery(run) == reason
    assert _states(stack) == {
        "@0": "completed",
        "@1": "completed",
        "@2": "cancelled",
        "@3": "cancelled",
        "@4": "cancelled",
    }
    for key in ("@2", "@3", "@4"):
        node = stack.store.get_node(stack.run_id, key)
        assert node is not None
        assert node.handle is None
        assert "job_id" not in node.links
    assert len(model.requests) == 2
    assert _questions(stack) == []
    assert run_usage(stack.store, stack.run_id)["cost_usd"] == pytest.approx(1.8)

    await stack.views.show(stack.run_id)
    assert _cards(stack)[-1]["status"] == "interrupted"
    assert _cards(stack)[-1]["error"] == reason


@pytest.mark.asyncio
async def test_call_whose_start_was_under_way_when_the_limit_was_reached_does_not_start(
    stack: WorkflowStack,
) -> None:
    """A queued call that got its place just before the limit was reached starts nothing and ends the run if idle."""
    gate = await _over_the_limit(stack)
    places = stack.engine._runs[stack.run_id].places
    assert places is not None
    started = False

    async def start() -> None:
        nonlocal started
        started = True

    places.working.add("@2")
    await stack.engine.start_queued(stack.run_id, "@2", start, epoch=places.epoch)

    assert (started, "@2" in places.working, len(stack.models["watcher"].requests)) == (False, False, 2)
    gate.set()
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)


@pytest.mark.asyncio
async def test_resume_with_higher_limit_continues_and_reuses_completed_nodes(stack: WorkflowStack) -> None:
    """Resuming without a higher limit is refused; resuming with a higher limit reuses saved nodes and runs the rest."""
    gate = await _over_the_limit(stack)
    gate.set()
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)
    assert len(stack.models["watcher"].requests) == 2

    # Without raising max_cost_usd (or with a limit not above spent), resume is refused.
    with pytest.raises(CallFailed, match=r"max_cost_usd above \$1\.80"):
        await stack.call("workflow_write", action="resume", run_id=stack.run_id, call_id="resume-same")
    with pytest.raises(CallFailed, match=r"max_cost_usd above \$1\.80"):
        await stack.call(
            "workflow_write",
            action="resume",
            run_id=stack.run_id,
            max_cost_usd=1.8,
            call_id="resume-equal",
        )
    with pytest.raises(CallFailed, match="max_cost_usd must be a positive amount in USD"):
        await stack.call("workflow_write", action="resume", run_id=stack.run_id, max_cost_usd=0, call_id="resume-zero")
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED

    # Resuming with a higher limit reuses completed nodes without re-running them, then stops at the new limit.
    handle = json.loads(
        await stack.call("workflow_write", action="resume", run_id=stack.run_id, max_cost_usd=2.5, call_id="resume-up"),
    )
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)
    assert stack.store.get_run(stack.run_id).max_cost_usd == 2.5

    assert (await stack.submit("@0", "agent", {"prompt": "Look into part 0."})).cached is True
    assert (await stack.submit("@1", "agent", {"prompt": "Look into part 1."})).cached is True
    assert len(stack.models["watcher"].requests) == 2

    # @2 spends 0.60 -> 2.40 < 2.50, so it finishes and the run stays running.
    assert await stack.result("@2", "agent", {"prompt": "Look into part 2."}) == "done"
    assert len(stack.models["watcher"].requests) == 3
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING

    # @3 spends 0.60 -> 3.00 >= 2.50, so the next call is refused at the new limit.
    assert await stack.result("@3", "agent", {"prompt": "Look into part 3."}) == "done"
    assert await _agent(stack, 4) == "queued"
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)
    run = stack.store.get_run(stack.run_id)
    assert run.error == "Stopped at the cost limit ($3.00 of $2.50)."
    assert handle["run_id"] == stack.run_id


@pytest.mark.asyncio
async def test_further_turn_of_an_agent_stops_at_the_limit_without_starting_correction(stack: WorkflowStack) -> None:
    """A schema correction turn is new spending: at the limit it does not start and the run ends interrupted."""
    await stack.start(max_cost_usd=0.5, max_concurrent=1)
    good = '```json\n{"ok": true}\n```'
    model = stack.child_script(answer("no json here", _usd(0.6)), answer(good, _usd(0.1)))
    ask = {"prompt": "Does it hold?", "schema": {"type": "object", "required": ["ok"]}}

    await stack.submit("@0", "agent", ask)
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)

    assert len(model.requests) == 1
    assert _states(stack)["@0"] == "cancelled"
    assert stack.store.get_run(stack.run_id).error == "Stopped at the cost limit ($0.60 of $0.50)."
    assert run_usage(stack.store, stack.run_id)["cost_usd"] == pytest.approx(0.6)

    await stack.resume(stack.run_id, max_cost_usd=1.0)
    assert await stack.result("@0", "agent", ask) == {"ok": True}
    assert len(model.requests) == 2


@pytest.mark.asyncio
async def test_further_turn_that_a_call_finds_due_stops_at_the_limit(stack: WorkflowStack) -> None:
    """Reconciling a finished turn after a restart starts no correction turn over the limit and ends interrupted."""
    await stack.start(max_cost_usd=0.5, max_concurrent=1)
    gate = asyncio.Event()
    wrong = [Await(gate.wait), *answer("no json here", _usd(0.6))]
    model = stack.child_script(wrong, answer('```json\n{"ok": true}\n```', _usd(0.1)))
    ask = {"prompt": "Does it hold?", "schema": {"type": "object", "required": ["ok"]}}
    await stack.submit("@0", "agent", ask)
    await stack.until(lambda: len(model.requests) == 1)
    for waiting in list(stack.engine._runs[stack.run_id].tasks):
        stack.engine._runs[stack.run_id].tasks.discard(waiting)
        waiting.cancel()
    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    assert await stack.maintain() == [stack.run_id]
    job_id = stack.store.get_node(stack.run_id, "@0").handle.ref
    gate.set()
    jobs = stack.jobs.retained_jobs
    await stack.until(lambda: all(job.status in TERMINAL_STATUSES for job in jobs() if job.job_id == job_id))

    receipt = await stack.submit("@0", "agent", ask)
    assert receipt.state == "queued"
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)
    assert len(model.requests) == 1
    assert stack.store.get_run(stack.run_id).error == "Stopped at the cost limit ($0.60 of $0.50)."


@pytest.mark.skipif(not background_script_supervision_supported(), reason="Local scripts require process supervision.")
@pytest.mark.asyncio
async def test_reload_reports_after_both_inherited_parallel_agents_finish_over_budget(
    local_stack: LocalWorkflowStack,  # noqa: F811 - pytest fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay can collect both finished jobs and report, even when the first one alone crosses the cap."""
    local_stack.context.config.models["default"].pricing = ModelPricing(input=1, output=2)
    local_stack.show()
    local_stack.engine.agents = local_stack._agents
    local_stack.script_agents(monkeypatch)
    gate = asyncio.Event()
    model = local_stack.child_script(*[[Await(gate.wait), *_turn(1.2)] for _ in range(2)])
    run = await local_stack.start(
        """\
from mindroom.workflow import agent, parallel


def main(args):
    return {"report": parallel(lambda: agent("First finding"), lambda: agent("Second finding"))}
""",
        **_LIMIT,
    )
    assert run.state is WorkflowRunState.RUNNING, run.error
    keys = ("/0:p0@0", "/0:p1@0")
    await local_stack.until(lambda: all(_states(local_stack).get(key) == "running" for key in keys))
    await local_stack.until(lambda: len(model.requests) == 2)
    await local_stack.scripts.revoke(local_stack.attempt.run_id, reason=PLUGIN_TOOLS_CHANGED)
    ended = await local_stack.scripts.reconcile_durable(run_id=local_stack.attempt.run_id)
    assert ended.state is ScriptRunState.INTERRUPTED
    assert (await local_stack.engine.settle(run, replay=True)).state is WorkflowRunState.STARTING

    gate.set()
    await local_stack.until(lambda: all(local_stack.node_job(key).status == "completed" for key in keys))
    assert {
        node.key: (node.attempt, node.state) for node in local_stack.store.nodes(run.run_id) if node.key in keys
    } == dict.fromkeys(keys, (1, WorkflowNodeState.RUNNING))

    assert await local_stack.maintain() == [run.run_id]
    done = await local_stack.engine.wait(run.run_id)
    assert (done.attempt, done.state) == (2, WorkflowRunState.COMPLETED), done.error
    assert done.result == {"report": ["done", "done"]}
    assert len(model.requests) == 2
    assert run_usage(local_stack.store, run.run_id)["cost_usd"] == pytest.approx(2.4)


@pytest.mark.skipif(not background_script_supervision_supported(), reason="Local scripts require process supervision.")
@pytest.mark.parametrize("first", ["tool", "agent"], ids=["tool_first", "agent_first"])
@pytest.mark.asyncio
async def test_reload_cannot_report_over_budget_after_adopting_an_indeterminate_tool(
    local_stack: LocalWorkflowStack,  # noqa: F811 - pytest fixture
    monkeypatch: pytest.MonkeyPatch,
    first: str,
) -> None:
    """Catching a partial failure cannot turn an over-budget replay with an uncertain write into a report."""
    local_stack.context.config.models["default"].pricing = ModelPricing(input=1, output=2)
    local_stack.show()
    local_stack.engine.agents = local_stack._agents
    local_stack.script_agents(monkeypatch)
    finish_agent = asyncio.Event()
    model = local_stack.child_script([Await(finish_agent.wait), *_turn(1.2)])
    local_stack.counting_tool.after_effect = asyncio.Event().wait
    run = await local_stack.start(
        """\
from mindroom.workflow import PartialFailure, agent, parallel, tool


def main(args):
    try:
        return parallel(lambda: agent("Make a finding"), lambda: tool("counter", "append", line="once"))
    except PartialFailure as e:
        return e.ok
""",
        **_LIMIT,
    )
    agent_key, tool_key = "/0:p0@0", "/0:p1@0"
    await local_stack.until(lambda: len(model.requests) == 1 and local_stack.counting_tool.lines == ["once"])
    first_attempt = local_stack.attempt.run_id
    await local_stack.scripts.revoke(first_attempt, reason=PLUGIN_TOOLS_CHANGED)
    assert (await local_stack.scripts.reconcile_durable(run_id=first_attempt)).state is ScriptRunState.INTERRUPTED
    assert (await local_stack.engine.settle(run, replay=True)).state is WorkflowRunState.STARTING
    saved_tool = local_stack.store.get_node(run.run_id, tool_key)
    assert saved_tool is not None
    assert (saved_tool.attempt, saved_tool.state) == (1, WorkflowNodeState.INDETERMINATE)

    finish_agent.set()
    await local_stack.until(lambda: local_stack.node_job(agent_key).status == "completed")
    assert _states(local_stack)[agent_key] == "running"

    submit = nodes_module.submit_node
    first_submitted = asyncio.Event()

    async def ordered_submit(
        engine: WorkflowEngine,
        attempt: ScriptRunRecord,
        request: NodeRequest,
        *,
        continuation: str | None = None,
    ) -> NodeReceipt:
        if request.kind in {"agent", "tool"} and request.kind != first:
            await first_submitted.wait()
        receipt = await submit(engine, attempt, request, continuation=continuation)
        if request.kind == first:
            first_submitted.set()
        return receipt

    monkeypatch.setattr(nodes_module, "submit_node", ordered_submit)
    assert await local_stack.maintain() == [run.run_id]
    done = await local_stack.engine.wait(run.run_id)

    assert local_stack.counting_tool.lines == ["once"]
    assert len(model.requests) == 1
    assert (done.attempt, done.state, done.result, done.error) == (
        2,
        WorkflowRunState.INTERRUPTED,
        None,
        "Stopped at the cost limit ($1.20 of $1.00).",
    )
    assert local_stack.attempt.cancel_requested_at is not None
    assert local_stack.attempt.cancellation_reason == done.error


@pytest.mark.parametrize("blocker", ["failed-agent", "sleep"])
@pytest.mark.asyncio
async def test_reload_does_not_report_an_unclean_over_budget_drain(stack: WorkflowStack, blocker: str) -> None:
    """An inherited job that fails, or a timer still waiting, prevents an over-budget report."""
    await stack.start(**_LIMIT)
    gate = asyncio.Event()

    async def fail() -> None:
        msg = "The model failed."
        raise RuntimeError(msg)

    first, sibling = "/0:p0@0", "/0:p1@0"
    work, other_work = {"prompt": "Finish the report"}, {"prompt": "Second finding"}
    model = stack.child_script([Await(gate.wait), *_turn(1.2)], [Await(gate.wait), Await(fail)])
    assert (await stack.submit(first, "agent", work)).state == "running"
    await stack.until(lambda: len(model.requests) == 1)
    if blocker == "failed-agent":
        assert (await stack.submit(sibling, "agent", other_work)).state == "running"
        await stack.until(lambda: len(model.requests) == 2)
    else:
        assert (await stack.submit(sibling, "sleep", {"seconds": 600})).state == "waiting"

    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    assert await stack.maintain() == [stack.run_id]
    gate.set()
    await stack.until(lambda: stack.node_job(first).status == "completed")
    if blocker == "failed-agent":
        await stack.until(lambda: stack.node_job(sibling).status == "failed")
    assert _states(stack) == {first: "running", sibling: "running" if blocker == "failed-agent" else "waiting"}

    assert (await stack.submit(first, "agent", work)).state == "completed"
    if blocker == "failed-agent":
        # Replay encounters the failed job, but cannot start a fresh turn at the cap.
        assert (await stack.submit(sibling, "agent", other_work)).state == "queued"
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)
    done = stack.store.get_run(stack.run_id)
    assert (done.attempt, done.result, done.error) == (2, None, "Stopped at the cost limit ($1.20 of $1.00).")
    assert len(model.requests) == (2 if blocker == "failed-agent" else 1)


@pytest.mark.parametrize("first", ["agent", "sleep"])
@pytest.mark.asyncio
async def test_replay_can_report_over_budget_with_an_expired_inherited_sleep(stack: WorkflowStack, first: str) -> None:
    """An expired timer cannot block settlement grace, even when replay reaches the agent first."""
    await stack.start(**_LIMIT)
    gate = asyncio.Event()
    stack.child_script([Await(gate.wait), *_turn(1.2)])
    work: dict[str, object] = {"prompt": "Make a finding"}
    delay: dict[str, object] = {"seconds": 600}
    assert (await stack.submit("@0", "agent", work)).state == "running"
    assert (await stack.submit("@1", "sleep", delay)).state == "waiting"

    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    assert await stack.maintain() == [stack.run_id]
    run = stack.store.get_run(stack.run_id)
    timer = stack.store.get_node(run.run_id, "@1")
    assert timer is not None
    assert (timer.attempt, timer.state) == (1, WorkflowNodeState.WAITING)
    # Make the saved deadline elapse during reload without depending on wall-clock timing.
    assert stack.store.update_node(
        run.run_id,
        timer.key,
        timer.generation,
        run.epoch,
        links={"wake_at": "2000-01-01T00:00:00Z"},
    )
    gate.set()
    await stack.until(lambda: stack.node_job("@0").status == "completed")
    calls = [("@0", "agent", work), ("@1", "sleep", delay)]
    for key, kind, args in calls if first == "agent" else reversed(calls):
        assert (await stack.submit(key, kind, args)).state == "completed"

    await stack.finish_attempt(result="the report")
    done = stack.store.get_run(run.run_id)
    assert (done.attempt, done.state, done.result) == (2, WorkflowRunState.COMPLETED, "the report"), done.error
    assert run_usage(stack.store, run.run_id)["cost_usd"] == pytest.approx(1.2)


@pytest.mark.asyncio
async def test_unclean_over_budget_finish_waits_for_an_in_flight_agent(stack: WorkflowStack) -> None:
    """An inherited agent still runs without a slot in this attempt and must finish before the cap stops it."""
    await stack.start(**_LIMIT)
    gate = asyncio.Event()
    model = stack.child_script([Await(gate.wait), *_turn()], _turn(1.2))
    assert await _agent(stack, 0) == "running"
    await stack.until(lambda: len(model.requests) == 1)
    assert await stack.result("@1", "agent", {"prompt": "Go over the cap"}) == "done"

    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    assert await stack.maintain() == [stack.run_id]
    failure = await stack.submit("@2", "error", {"type": "ValueError", "message": "A caught script error"})
    assert failure.state == "failed"
    async with stack.http() as client:
        report = {"result": "partial report"}
        assert (await client.post("finish", json=report)).status_code == 503
        run = stack.store.get_run(stack.run_id)
        assert (run.state, run.result) == (WorkflowRunState.RUNNING, None)
        assert stack.engine.places_for(run).budget_recheck
        assert stack.attempt.cancel_requested_at is None
        assert stack.node_job("@0").status not in TERMINAL_STATUSES

        gate.set()
        await stack.until(lambda: stack.node_job("@0").status == "completed")
        assert (await client.post("finish", json=report)).status_code == 409

    done = stack.store.get_run(stack.run_id)
    assert (done.state, done.result, done.error) == (
        WorkflowRunState.INTERRUPTED,
        None,
        "Stopped at the cost limit ($1.80 of $1.00).",
    )
    # Revocation precedes reconciliation, which records the inherited agent's spend.
    assert stack.attempt.cancellation_reason == "Stopped at the cost limit ($1.20 of $1.00)."
    assert stack.node_job("@0").status == "completed"


@pytest.mark.asyncio
async def test_reload_interrupts_budget_refusal_after_unattached_agent_finishes(stack: WorkflowStack) -> None:
    """Replay can stall on a refused call before it reaches an agent that outlived the old attempt."""
    await stack.start(**_LIMIT)
    gate = asyncio.Event()
    model = stack.child_script([Await(gate.wait), *_turn()], _turn(1.2))
    tool = tool_args("counter", "append", line="once")
    uncached = {"cached": False}

    assert await stack.result("@0", "tool", tool, uncached) == "appended"
    assert await _agent(stack, 1) == "running"
    await stack.until(lambda: len(model.requests) == 1)
    assert await stack.result("@2", "agent", {"prompt": "Go over the cap"}) == "done"

    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    assert await stack.maintain() == [stack.run_id]
    assert (await stack.submit("@0", "tool", tool, uncached)).state == "queued"
    await stack.maintain()
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING
    assert stack.node_job("@1").status not in TERMINAL_STATUSES

    gate.set()
    await stack.until(lambda: stack.node_job("@1").status in TERMINAL_STATUSES)
    await stack.maintain()
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)

    run = stack.store.get_run(stack.run_id)
    refused = stack.store.get_node(stack.run_id, "@0")
    assert run.attempt == 2
    assert run_usage(stack.store, stack.run_id)["cost_usd"] == pytest.approx(1.8)
    assert run.error == "Stopped at the cost limit ($1.80 of $1.00)."
    assert await stack.engine.delivery(run) == run.error
    assert refused is not None
    assert (refused.state, refused.handle) == (WorkflowNodeState.CANCELLED, None)
    assert _states(stack)["@1"] == "completed"
    assert stack.counting_tool.lines == ["once"]
    assert len(model.requests) == 2


@pytest.mark.asyncio
async def test_maintenance_defers_a_contended_budget_recheck(stack: WorkflowStack) -> None:
    """One maintenance pass must recheck after the run lock opens, without waiting for it inline."""
    await stack.start(**_LIMIT)
    finish = asyncio.Event()
    model = stack.child_script([Await(finish.wait), *_turn()], _turn(1.2))
    assert await _agent(stack, 0) == "running"
    await stack.until(lambda: len(model.requests) == 1)
    assert await stack.result("@1", "agent", {"prompt": "Go over the cap"}) == "done"

    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    assert await stack.maintain() == [stack.run_id]
    assert await _agent(stack, 2) == "queued"
    run = stack.store.get_run(stack.run_id)
    assert stack.engine.places_for(run).budget_recheck
    finish.set()
    await stack.until(lambda: stack.node_job("@0").status == "completed")

    cond = stack.engine.condition(stack.run_id)
    locked, release = asyncio.Event(), asyncio.Event()

    async def hold_condition() -> None:
        async with cond:
            locked.set()
            await release.wait()

    async with asyncio.TaskGroup() as tasks, asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        tasks.create_task(hold_condition())
        await locked.wait()
        await stack.maintain()
        release.set()

    async with cond:
        with suppress(TimeoutError):
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                await cond.wait_for(lambda: stack.store.get_run(stack.run_id).state is not WorkflowRunState.RUNNING)
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED


@pytest.mark.parametrize("wait_before_reload", [True, False], ids=["parked-before-reload", "parked-after-reload"])
@pytest.mark.asyncio
async def test_reload_budget_stop_after_unattached_peer_reader_finishes(
    stack: WorkflowStack,
    wait_before_reload: bool,
) -> None:
    """Waking a reader that replay never reached must not take a slot in the new attempt."""
    await stack.start(**_LIMIT)
    read_mail = asyncio.Event()
    read = calls(tool_call("read_peer_messages", "read", wait_seconds=600))
    model = stack.child_script([Await(read_mail.wait), *read], _turn(1.2), answer("Must not start"))
    tool = tool_args("counter", "append", line="once")
    uncached = {"cached": False}

    assert await stack.result("@0", "tool", tool, uncached) == "appended"
    reader = {"prompt": "Wait for mail", "name": "reader"}
    assert (await stack.submit("@1", "agent", reader, {"name": "reader", "timeout": 60})).state == "running"
    await stack.until(lambda: len(model.requests) == 1)
    if wait_before_reload:
        read_mail.set()
        await stack.until(lambda: stack.store.get_node(stack.run_id, "@1").waiting_on == "peer")
    assert await stack.result("@2", "agent", {"prompt": "Go over the cap"}) == "done"

    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    assert await stack.maintain() == [stack.run_id]
    assert (await stack.submit("@0", "tool", tool, uncached)).state == "queued"
    places = stack.engine._runs[stack.run_id].places
    assert places is not None
    read_mail.set()
    await stack.until(lambda: stack.store.get_node(stack.run_id, "@1").waiting_on == "peer")
    await stack.maintain()
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING
    assert stack.node_job("@1").status not in TERMINAL_STATUSES

    await stack.result("@3", "send", {"to": "reader", "text": "Continue"})
    await stack.until(lambda: stack.node_job("@1").status in TERMINAL_STATUSES)
    assert len(model.requests) == 2
    await stack.maintain()
    assert not places.working
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)
    run = stack.store.get_run(stack.run_id)
    assert (run.attempt, run.error) == (2, "Stopped at the cost limit ($1.20 of $1.00).")
    assert (_states(stack)["@0"], _states(stack)["@1"]) == ("cancelled", "indeterminate")
    assert stack.counting_tool.lines == ["once"]


@pytest.mark.asyncio
async def test_timed_waiter_from_before_reload_cannot_interrupt_replay(stack: WorkflowStack) -> None:
    """A timed wait survives a reload, but it cannot release a slot or check budget for the new attempt."""
    await stack.start(**_LIMIT)
    gate = asyncio.Event()
    model = stack.child_script([Await(gate.wait), *_turn()], _turn(1.2))
    first, second = {"prompt": "Timed work"}, {"prompt": "Go over the cap"}
    await stack.submit("@0", "agent", first, {"timeout": 60})
    timed_job = stack.node_job("@0").job_id
    [waiter] = [task for task in stack.engine._runs[stack.run_id].tasks if task.get_name().endswith(timed_job)]
    await stack.until(lambda: len(model.requests) == 1)
    assert await stack.result("@1", "agent", second) == "done"

    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    assert await stack.maintain() == [stack.run_id]
    gate.set()
    await waiter

    replayed = [await stack.submit(key, "agent", args) for key, args in (("@0", first), ("@1", second))]
    assert [(node.state, node.cached) for node in replayed] == [("completed", True)] * 2
    await stack.finish_attempt(result=[node.result for node in replayed])
    run = stack.store.get_run(stack.run_id)
    assert (run.attempt, run.state, run.result) == (2, WorkflowRunState.COMPLETED, ["done", "done"])
    assert len(model.requests) == 2


@pytest.mark.asyncio
async def test_budget_counts_rerun_turns_and_cached_nodes_do_not_move_it(stack: WorkflowStack) -> None:
    """Reusing a saved call spends nothing; rerunning it adds the new turn's cost and stops at the limit."""
    await stack.start(**_LIMIT)
    stack.child_script(_turn(), _turn())
    assert await stack.result("@0", "agent", {"prompt": "Look into it."}) == "done"
    await stack.end_attempt(ScriptRunState.FAILED)

    await stack.resume(stack.run_id)
    assert (await stack.submit("@0", "agent", {"prompt": "Look into it."})).cached
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING
    await stack.end_attempt(ScriptRunState.FAILED)

    await stack.resume(stack.run_id, rerun=["n1"])
    assert await stack.result("@0", "agent", {"prompt": "Look into it."}) == "done"
    assert await _agent(stack, 1) == "queued"
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)
    assert stack.store.get_run(stack.run_id).error == "Stopped at the cost limit ($1.20 of $1.00)."


@pytest.mark.asyncio
async def test_without_a_limit_nothing_stops(stack: WorkflowStack) -> None:
    """A run that names no limit spends what its agents cost and keeps running."""
    await stack.start(max_concurrent=2)
    stack.child_script(_turn(1.2), _turn(), _turn())

    for index in range(3):
        assert await stack.result(f"@{index}", "agent", {"prompt": f"Look into part {index}."}) == "done"

    assert _questions(stack) == []
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
async def test_cost_limit_under_a_cent_formats_amounts(stack: WorkflowStack) -> None:
    """Amounts under a cent keep up to six decimal places instead of rounding to `$0.00`."""
    await stack.start(max_cost_usd=0.000001, max_concurrent=1)
    stack.child_script(_turn(0.00042))
    assert await stack.result("@0", "agent", {"prompt": "Look into part 0."}) == "done"
    assert await _agent(stack, 1) == "queued"
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.INTERRUPTED)

    assert stack.store.get_run(stack.run_id).error == "Stopped at the cost limit ($0.00042 of $0.000001)."


@pytest.mark.asyncio
async def test_start_workflow_saves_the_limit_and_refuses_one_that_is_no_amount(stack: WorkflowStack) -> None:
    """`max_cost_usd` is the run's, and anything but a positive number is refused before a run exists."""
    source = "def main(args):\n    return 'counted'\n"
    handle = json.loads(await stack.call("workflow_write", action="start", source=source, max_cost_usd=2.5))

    assert stack.store.get_run(handle["run_id"]).max_cost_usd == 2.5
    for wrong in (0, -1, "much", float("inf"), float("nan")):
        with pytest.raises(CallFailed, match="max_cost_usd must be a positive amount in USD"):
            await stack.call(
                "workflow_write",
                action="start",
                source=source,
                max_cost_usd=wrong,
                call_id=f"wrong-{wrong}",
            )
    assert len(stack.store.list_runs()) == 1


@pytest.mark.parametrize(("notice_usd", "large"), [(10, True), (0, False)])
@pytest.mark.asyncio
async def test_large_notice_fires_when_the_projection_passes_ten_dollars(
    stack: WorkflowStack,
    notice_usd: float,
    large: bool,
) -> None:
    """A run whose projected cost passes the operator's amount is marked large, once; 0 turns that test off."""
    stack.limits = WorkflowLimits(large_run_notice_usd=notice_usd)
    await stack.start(title="Audit", job_id="job-1", max_concurrent=1)
    stack.child_script(_turn(6.0), [Await(asyncio.Event().wait), *_turn()])
    assert await stack.result("@0", "agent", {"prompt": "Look into part 0."}) == "done"
    # The first agent's place may still be its own for a moment: the second starts then or right after.
    assert await _agent(stack, 1) in ("running", "queued")
    await stack.until(lambda: _states(stack)["@1"] == "running")

    # One turn of 6 USD ended and one agent is still to end: 6 spent, and 6 more projected.
    await stack.views.show(stack.run_id)
    await stack.views.show(stack.run_id)

    log = ["Large run: 2 agents, about $12.00 projected."] if large else []
    assert (stack.store.get_run(stack.run_id).large, stack.store.log(stack.run_id)) == (large, log)
    await stack.engine.cancel(stack.run_id, reason="Done.")


@pytest.mark.asyncio
async def test_nested_run_does_not_launch_at_parents_cost_limit(stack: WorkflowStack) -> None:
    """An already-exhausted parent stops the child before it starts a script."""
    parent = await stack.start(max_cost_usd=1)
    stack.store.add_usage(parent.run_id, "@0", 1, 1, parent.attempt, {"cost_usd": 1.0}, epoch=parent.epoch)
    child = await stack.start(parent_run_id=parent.run_id, parent_node_key="@0", owner="nested:child")
    assert child.script_run_id is None
    assert (child.state, child.error) == (WorkflowRunState.INTERRUPTED, "Stopped at the cost limit ($1.00 of $1.00).")


@pytest.mark.asyncio
async def test_nested_run_stops_at_ancestors_cost_limit_and_parent_stops_too(stack: WorkflowStack) -> None:
    """A nested run enforces its ancestors' cost limits: after exceeding parent's $0.10, no second inner agent starts."""
    await stack.start(max_cost_usd=0.10, max_concurrent=1)
    parent = stack.run_id
    model = stack.child_script(_turn(0.20), _turn(0.20))

    start_inner = tool_args(
        "workflow",
        "workflow_write",
        action="start",
        source="def main(args): return 'inner'",
        max_concurrent=1,
    )
    await stack.submit("@0", "tool", start_inner)
    # Queue a second call in the parent behind the nested run; it must never start once the parent limit is hit.
    assert await _agent(stack, 1) == "queued"
    await stack.until(lambda: [run.state for run in stack.store.child_runs(parent)] == [WorkflowRunState.RUNNING])
    [inner] = stack.store.child_runs(parent)
    assert inner.max_cost_usd is None

    stack.run_id = inner.run_id
    assert await _agent(stack, 0) == "running"
    assert await _agent(stack, 1) == "queued"
    await stack.until(lambda: stack.store.get_run(inner.run_id).state is WorkflowRunState.INTERRUPTED)

    reason = "Stopped at the cost limit ($0.20 of $0.10)."
    ended_inner = stack.store.get_run(inner.run_id)
    assert (ended_inner.state, ended_inner.error) == (WorkflowRunState.INTERRUPTED, reason)
    inner_second = stack.store.get_node(inner.run_id, "@1")
    assert inner_second is not None
    assert (inner_second.state, inner_second.handle) == (WorkflowNodeState.CANCELLED, None)

    stack.run_id = parent
    await stack.until(lambda: stack.store.get_run(parent).state is WorkflowRunState.INTERRUPTED)
    ended_parent = stack.store.get_run(parent)
    assert (ended_parent.state, ended_parent.error) == (WorkflowRunState.INTERRUPTED, reason)
    assert len(model.requests) == 1
    assert run_usage(stack.store, parent)["cost_usd"] == pytest.approx(0.20)
    queued_parent = stack.store.get_node(parent, "@1")
    assert queued_parent is not None
    assert (queued_parent.state, queued_parent.handle) == (WorkflowNodeState.CANCELLED, None)


@pytest.mark.asyncio
async def test_nested_run_with_lower_own_limit_stops_without_stopping_parent(stack: WorkflowStack) -> None:
    """A nested run with a tighter limit stops at its own limit while its under-budget parent keeps running."""
    await stack.start(max_cost_usd=1.0, max_concurrent=2)
    parent = stack.run_id
    model = stack.child_script(_turn(0.20), _turn(0.20))

    start_inner = tool_args(
        "workflow",
        "workflow_write",
        action="start",
        source="def main(args): return 'inner'",
        max_cost_usd=0.10,
    )
    await stack.submit("@0", "tool", start_inner)
    await stack.until(lambda: [run.state for run in stack.store.child_runs(parent)] == [WorkflowRunState.RUNNING])
    [inner] = stack.store.child_runs(parent)

    stack.run_id = inner.run_id
    assert await stack.result("@0", "agent", {"prompt": "First inner agent."}) == "done"
    assert await _agent(stack, 1) == "queued"
    await stack.until(lambda: stack.store.get_run(inner.run_id).state is WorkflowRunState.INTERRUPTED)
    assert stack.store.get_run(inner.run_id).error == "Stopped at the cost limit ($0.20 of $0.10)."

    stack.run_id = parent
    await _settled(stack, "@0")
    parent_launch = stack.store.get_node(parent, "@0")
    assert parent_launch is not None
    assert parent_launch.state is WorkflowNodeState.CANCELLED
    assert parent_launch.error is not None
    assert parent_launch.error["kind"] == "interrupted"
    assert stack.store.get_run(parent).state is WorkflowRunState.RUNNING
    assert await stack.result("@1", "agent", {"prompt": "Parent continues."}) == "done"
    assert len(model.requests) == 2
    assert stack.store.get_run(parent).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
@pytest.mark.parametrize("child_cap", [None, 0.10], ids=["inherited", "explicit"])
async def test_raising_parent_limit_continues_only_a_child_without_its_own_exhausted_cap(
    stack: WorkflowStack,
    child_cap: float | None,
) -> None:
    """Increasing the parent's allowance helps an unauthored child cap but doesn't override an explicit one."""
    inner_source = "def main(args):\n    return 'inner'\n"
    launch = tool_args("workflow", "workflow_write", action="start", source=inner_source, max_cost_usd=child_cap)
    await stack.start(max_cost_usd=0.10, max_concurrent=1)
    parent = stack.run_id
    assert lookup_workflow_budget_binding(parent) is not None
    model = stack.child_script(answer("first", _usd(0.20)), answer("next", _usd(0.20)))

    await stack.submit("@0", "tool", launch)
    await stack.until(lambda: [run.state for run in stack.store.child_runs(parent)] == [WorkflowRunState.RUNNING])
    [child] = stack.store.child_runs(parent)
    assert child.max_cost_usd == child_cap

    stack.run_id = child.run_id
    assert await stack.result("@0", "agent", {"prompt": "First"}) == "first"
    assert await _agent(stack, 1) == "queued"
    await stack.until(lambda: stack.store.get_run(child.run_id).state is WorkflowRunState.INTERRUPTED)

    stack.run_id = parent
    await stack.until(lambda: stack.store.get_run(parent).state is WorkflowRunState.INTERRUPTED)
    stopped_node = stack.store.get_node(parent, "@0")
    assert stopped_node is not None
    assert stopped_node.state is not WorkflowNodeState.COMPLETED
    assert len(model.requests) == 1

    await stack.call("workflow_write", action="resume", run_id=parent, max_cost_usd=1.0, call_id="raise-parent-limit")
    await stack.until(lambda: stack.store.get_run(parent).attempt == 2)

    replayed = await stack.submit("@0", "tool", launch)
    assert replayed.cached is False
    if child_cap is not None:
        settled = await stack.settled(replayed)
        assert "already spent $0.20 (limit $0.10)" in str(settled.error or settled.result)
        assert stack.store.get_run(child.run_id).attempt == 1
        assert len(model.requests) == 1
        return
    await stack.until(
        lambda: (
            stack.store.get_run(child.run_id).state is WorkflowRunState.RUNNING
            and stack.store.get_run(child.run_id).attempt == 2
        ),
    )
    assert [run.run_id for run in stack.store.child_runs(parent)] == [child.run_id]
    assert run_usage(stack.store, parent)["attempt_cost_usd"] == pytest.approx(0.0)

    stack.run_id = child.run_id
    first_replayed = await stack.submit("@0", "agent", {"prompt": "First"})
    assert (first_replayed.cached, first_replayed.result) == (True, "first")
    second = await stack.result("@1", "agent", {"prompt": "Second"})
    assert second == "next"
    await stack.finish_attempt(result=f"{first_replayed.result}{second}")

    stack.run_id = parent
    await _settled(stack, "@0")
    parent_node = stack.store.get_node(parent, "@0")
    assert parent_node is not None
    assert (parent_node.state, parent_node.result) == (WorkflowNodeState.COMPLETED, "firstnext")
    await stack.finish_attempt(result=parent_node.result)
    assert stack.store.get_run(parent).result == "firstnext"
    assert len(model.requests) == 2
    reported = json.loads(await stack.call("workflow_read", action="get", run_id=parent))["usage"]
    assert (reported["attempt_cost_usd"], reported["cost_usd"]) == pytest.approx((0.20, 0.40))


@pytest.mark.asyncio
async def test_delegation_submitted_after_cost_limit_does_not_request_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the cost limit is already reached while another call drains, gated delegation asks for no approval."""
    options = {
        "extra_tools": ("workflow",),
        "other_agents": ("helper",),
        "delegate_to": ("helper",),
        "require_approval": ("run_subagent",),
        "pricing": ModelPricing(input=1, output=2),
    }
    with workflow_stack(tmp_path, **options) as gated:
        monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
        monkeypatch.setattr(agent_nodes, "RECHECK_SECONDS", 0.05)
        await gated.open_jobs()
        gated.script_agents(monkeypatch)
        await gated.start(max_concurrent=2, max_cost_usd=0.10)
        hold, decision = asyncio.Event(), asyncio.Event()
        gated.counting_tool.after_effect = hold.wait
        gated.resolver.hold_approvals = decision
        try:
            await gated.submit("@0", "tool", tool_args("counter", "append", line="pending"))
            await gated.until(lambda: bool(gated.counting_tool.lines))
            model = gated.child_script(answer("first", _usd(0.20)))
            assert await gated.result("@1", "agent", {"prompt": "First"}) == "first"
            assert run_usage(gated.store, gated.run_id)["cost_usd"] == pytest.approx(0.20)

            delegate = tool_args("delegate", "run_subagent", agent_name="helper", task="Do more work.")
            receipt = await gated.submit("@2", "tool", delegate)
            assert receipt.state == "queued"
            await asyncio.sleep(0.15)
            assert gated.resolver.asks == []
            assert len(model.requests) == 1

            hold.set()
            await gated.until(lambda: gated.store.get_run(gated.run_id).state is WorkflowRunState.INTERRUPTED)
            assert gated.resolver.asks == []
            assert gated.store.get_run(gated.run_id).error == "Stopped at the cost limit ($0.20 of $0.10)."
        finally:
            decision.set()
            hold.set()
            await gated.close()


@pytest.mark.asyncio
async def test_edited_resume_replacing_interrupted_nested_launch_does_not_repeat_write(stack: WorkflowStack) -> None:
    """Replacing an interrupted nested launch at @0 with another tool keeps that tool's completion across resumes."""
    launch = tool_args("workflow", "workflow_write", action="start", source="def main(args):\n    return 'inner'\n")
    append = tool_args("counter", "append", line="done")
    await stack.start(max_cost_usd=0.10, max_concurrent=1)
    parent = stack.run_id
    stack.child_script(answer("first", _usd(0.20)))

    await stack.submit("@0", "tool", launch)
    await stack.until(lambda: [run.state for run in stack.store.child_runs(parent)] == [WorkflowRunState.RUNNING])
    [child] = stack.store.child_runs(parent)

    stack.run_id = child.run_id
    assert await stack.result("@0", "agent", {"prompt": "First"}) == "first"
    assert await _agent(stack, 1) == "queued"
    await stack.until(lambda: stack.store.get_run(child.run_id).state is WorkflowRunState.INTERRUPTED)

    stack.run_id = parent
    await stack.until(lambda: stack.store.get_run(parent).state is WorkflowRunState.INTERRUPTED)

    edited = "def main(args):\n    return 'edited'\n"
    await stack.call(
        "workflow_write",
        action="resume",
        run_id=parent,
        source=edited,
        max_cost_usd=1.0,
        call_id="edit-to-append",
    )
    await stack.until(lambda: stack.store.get_run(parent).attempt == 2)

    assert await stack.result("@0", "tool", append) == "appended"
    assert stack.counting_tool.lines == ["done"]
    saved = stack.store.get_node(parent, "@0")
    assert saved is not None
    assert (saved.state, saved.result) == (WorkflowNodeState.COMPLETED, "appended")
    second_job = stack.store.get_run(parent).job_id
    assert second_job is not None
    await stack.finish_attempt(result="done")
    await stack.jobs.wait(second_job, owner=stack.context.execution_identity, depth=0)

    await stack.call("workflow_write", action="resume", run_id=parent, call_id="resume-again")
    await stack.until(lambda: stack.store.get_run(parent).attempt == 3)

    replayed = await stack.submit("@0", "tool", append)
    assert (replayed.state, replayed.cached, replayed.result) == ("completed", True, "appended")
    assert stack.counting_tool.lines == ["done"]


@pytest.mark.asyncio
async def test_resuming_nested_launch_with_boolean_instead_of_int_starts_new_child(stack: WorkflowStack) -> None:
    """Changing nested launch args from `1` to `True` starts a new child instead of reusing the integer-arg child."""
    inner_source = "def main(args):\n    return 'inner'\n"
    launch_int = tool_args("workflow", "workflow_write", action="start", source=inner_source, args={"enabled": 1})
    launch_bool = tool_args("workflow", "workflow_write", action="start", source=inner_source, args={"enabled": True})
    await stack.start(max_cost_usd=0.10, max_concurrent=1)
    parent = stack.run_id
    stack.child_script(answer("first", _usd(0.20)))

    await stack.submit("@0", "tool", launch_int)
    await stack.until(lambda: [run.state for run in stack.store.child_runs(parent)] == [WorkflowRunState.RUNNING])
    [old_child] = stack.store.child_runs(parent)

    stack.run_id = old_child.run_id
    assert await stack.result("@0", "agent", {"prompt": "First"}) == "first"
    assert await _agent(stack, 1) == "queued"
    await stack.until(lambda: stack.store.get_run(old_child.run_id).state is WorkflowRunState.INTERRUPTED)

    stack.run_id = parent
    await stack.until(lambda: stack.store.get_run(parent).state is WorkflowRunState.INTERRUPTED)

    edited = "def main(args):\n    return 'bool'\n"
    await stack.call(
        "workflow_write",
        action="resume",
        run_id=parent,
        source=edited,
        max_cost_usd=1.0,
        call_id="edit-bool-arg",
    )
    await stack.until(lambda: stack.store.get_run(parent).attempt == 2)

    await stack.submit("@0", "tool", launch_bool)
    await stack.until(lambda: any(run.state is WorkflowRunState.RUNNING for run in stack.store.child_runs(parent)))
    [active] = [run for run in stack.store.child_runs(parent) if run.state is WorkflowRunState.RUNNING]
    assert active.run_id != old_child.run_id

    stack.run_id = active.run_id
    info = await nodes_module.run_info(stack.engine, stack.attempt)
    assert info["args"] == {"enabled": True}
    assert info["args"]["enabled"] is True
    await stack.finish_attempt(result="checked args")

    stack.run_id = parent
    await _settled(stack, "@0")
    parent_node = stack.store.get_node(parent, "@0")
    assert parent_node is not None
    assert (parent_node.state, parent_node.result) == (WorkflowNodeState.COMPLETED, "checked args")


@pytest.mark.asyncio
async def test_resume_clamps_cumulative_workflow_cap_to_already_spent_plus_child_reserve(stack: WorkflowStack) -> None:
    """A resume under a fresh parent budget neither recharges earlier work nor replenishes the reserve."""
    gate = await _over_the_limit(stack)
    gate.set()
    run_id = stack.run_id
    await stack.until(lambda: stack.store.get_run(run_id).state is WorkflowRunState.INTERRUPTED)
    assert run_usage(stack.store, run_id)["cost_usd"] == pytest.approx(1.8)

    exhausted = RunCostBudget(1)
    exhausted.record_spend("child", 0.75, is_child=True)
    with run_cost_budget_scope(exhausted), pytest.raises(CallFailed, match="child_pool"):
        await stack.call("workflow_write", action="resume", run_id=run_id, max_cost_usd=10, call_id="exhausted")
    assert stack.store.get_run(run_id).state is WorkflowRunState.INTERRUPTED

    budget = RunCostBudget(1)
    budget.record_spend("other", 0.25, is_child=True)
    with run_cost_budget_scope(budget):
        await stack.call("workflow_write", action="resume", run_id=run_id, max_cost_usd=10, call_id="resume-clamped")
    await stack.until(lambda: stack.store.get_run(run_id).attempt == 2)
    assert stack.store.get_run(run_id).max_cost_usd == pytest.approx(2.3)
    assert (binding := lookup_workflow_budget_binding(run_id)) is not None
    assert binding.budget is budget
    assert (await stack.submit("@0", "agent", {"prompt": "Look into part 0."})).cached is True
    assert len(stack.models["watcher"].requests) == 2
    await stack.finish_attempt(result="Replayed")
    await stack.until(
        lambda: stack.store.get_run(run_id).state in (WorkflowRunState.COMPLETED, WorkflowRunState.INTERRUPTED),
    )
    assert lookup_workflow_budget_binding(run_id) is None


@pytest.mark.asyncio
async def test_workflow_rpc_charges_the_enclosing_delegated_subtree(stack: WorkflowStack) -> None:
    """Under A -> B -> workflow -> node, a Matrix gateway request doesn't inherit B's context but does charge its cap."""
    config, paths, owner = stack.context.config, stack.context.runtime_paths, stack.context.execution_identity
    budget = RunCostBudget(1)
    model = stack.child_script(
        calls(tool_call("append", "probe", line="work"), metrics=_usd(0.05)),
        answer("Partial"),
    )
    async with AsyncExitStack() as children:
        children.enter_context(run_cost_budget_scope(budget))
        parent_run_id = None
        ids = []
        for depth, cap in enumerate((0.50, 0.20)):
            child = prepare_child_turn(
                "watcher",
                "watcher",
                "Delegate work",
                owner=owner,
                config=config,
                runtime_paths=paths,
                depth=depth,
                budget_monitor=None,
                model=None,
                agent_mode="standard",
                previous=None,
                persona=None,
                max_cost_usd=cap,
            )
            await start_child_turn(
                child,
                parent_run_id=parent_run_id,
                config=config,
                runtime_paths=paths,
                caller_execution_identity=owner,
            )
            await children.enter_async_context(child_run_context(child, config=config, runtime_paths=paths))
            ids.append(child.delegation_id)
            parent_run_id = child.run_id
        a, b = ids
        budget.record_spend(b, 0.12, is_child=True)
        run = await reserve_workflow(
            WorkflowLimits(),
            stack.engine,
            stack.context,
            "child-workflow",
            {"source": "def main(args): return 1", "max_cost_usd": 0.07},
        )
        stack.run_id = run.run_id
        assert run.max_cost_usd == pytest.approx(0.07)
        await stack.engine.launch(run.run_id, stack.context)
        # Work in B's other subtree reduces the headroom to $0.04, below the workflow's own $0.07 cap.
        budget.register_child("other-child-of-b", b, None)
        budget.record_spend("other-child-of-b", 0.04, is_child=True)

        with detached_child_run_scope(), run_cost_budget_scope(None):
            assert running_child_id() is None
            found, remaining, _ = budget_for_child_admission(config, parent_workflow_id=run.run_id)
            assert found is budget
            assert remaining == pytest.approx(0.04)
            async with stack.http() as client:
                response = await client.post("nodes", json={"key": "@0", "kind": "agent", "args": {"prompt": "Probe"}})
                assert response.status_code == 200, response.text
            await stack.until(lambda: stack.store.get_node(run.run_id, "@0").state is WorkflowNodeState.INDETERMINATE)

        assert [bool(request.tools) for request in model.requests] == [True]
        assert budget.remaining_for_child(b) == 0
        assert budget.remaining_for_child(a) == pytest.approx(0.29)
        assert budget.child_spend_usd == pytest.approx(0.21)
