"""Accounting for workflow replies and their nested workflows and delegated turns."""

from __future__ import annotations

import asyncio
import json
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio

from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.ai_run_metadata import with_prior_usage
from mindroom.budgets.pricing import model_prices
from mindroom.budgets.spend import collect_monthly_spend
from mindroom.config.models import ModelPricing
from mindroom.constants import DIRECT_CHILD_RUNS_KEY, RECEIVED_DELEGATIONS_KEY
from mindroom.delegation.background import delegation_child
from mindroom.delegation.cost import receipts_metadata
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.state import DELEGATION_STATE_KEY, WORKFLOW_PROVENANCE_VERSION_KEY, DelegationState
from mindroom.event_journal.tool_jobs import WorkflowChildBinding, WorkflowDelegationKey
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import (
    EVENT_TURN_ENDED,
    EVENT_TURN_PAUSED,
    EVENT_TURN_RESOLVE_PLAN,
    TurnPlan,
    WorkflowPlan,
)
from mindroom.llm.errors import ProviderError
from mindroom.llm.provider import UsageReported
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.llm.usage import ProviderCall, RunMetrics, TokenCounts
from mindroom.run_telemetry import workflow_reply_summary
from mindroom.script_runs import manager
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_jobs.runtime import BackgroundOutcome, JobSpec
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions
from mindroom.workflow_runs import agent_nodes
from mindroom.workflow_runs.models import WorkflowRunState
from mindroom.workflow_runs.saved import save_source
from mindroom.workflow_runs.store import WorkflowRunStore
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    agent_cli_api,
    cli_window,
    install_scripted_shell,
    settled_receipt,
    shell_cli_owner,
)
from tests.providers.gemini_ollama_support import gemini_without_final_usage, priced_gemini_model
from tests.providers.golden_support import pipeline_provider
from tests.response_runner_helpers import _plain_request, _target
from tests.scripted_agent_helpers import raising
from tests.streaming_metadata_helpers import ai_run, assert_no_json_floats
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_mocks import install_model_providers
from tests.test_reply_endings_characterization import _ECHO_TOOL, _turn, echo_tool  # noqa: F401 - pytest fixture
from tests.test_turn_lifecycle_events import _publish_hooks
from tests.test_workflow_nested import _nested, _report
from tests.tool_job_helpers import job_child
from tests.usage_helpers import usage_rows
from tests.workflow_helpers import tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import Any

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.cost import DirectChildRun
    from mindroom.delegation.recovery import ChildToolEvidence
    from mindroom.delegation.state import DelegationChild
    from mindroom.hooks.context import TurnLifecycleContext, TurnPlanContext
    from mindroom.response_sources import SourceFate
    from mindroom.run_telemetry import RunTelemetry
    from mindroom.tool_jobs.runtime import BackgroundJob
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.test_reply_endings_characterization import _Turn
    from tests.workflow_helpers import WorkflowStack

pytestmark = pytest.mark.asyncio
_SOURCE = 'def main(args):\n    return args["text"]\n'


def _wire(turn: _Turn, stack: WorkflowStack) -> ToolRuntimeContext:
    """Give the reply and the script gateway the same live agent, requester, and workflow engine."""
    config = turn.bot.config
    config.defaults.allow_shell_without_worker = True
    config.background_tool_jobs.enabled = True
    turn.bot.orchestrator._workflow_runtime.engine = stack.engine
    context = turn.runner.deps.tool_runtime.build_turn_context(_target(), user_id="@user:localhost", turn_id=None)
    assert context is not None
    stack.context = stack.resolver.context = context
    stack.engine.served_by = lambda _: context.agent_name
    workspace = context.agent_workspace_root(create=True)
    save_source(workspace, "report", _SOURCE)
    return context


@pytest_asyncio.fixture
async def direct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_database: ResolvedStoreDatabase,
) -> AsyncIterator[tuple[_Turn, WorkflowStack]]:
    """Use the real reply, job and workflow stores; tests play the workflow process over its existing gateway seam."""
    monkeypatch.setattr(manager, "background_script_supervision_supported", lambda: True)
    turn = await _turn(tmp_path / "bot", monkeypatch, streaming=True, scripts={"default": []}, tools=("workflow",))
    with workflow_stack(tmp_path / "workflow", database=workflow_database) as stack:
        _wire(turn, stack)
        await stack.open_jobs()
        try:
            yield turn, stack
        finally:
            await stack.close()


def _planner(
    turn: _Turn,
    *extra: object,
    cap: float | None = None,
    name: str = "report",
) -> tuple[list[TurnPlanContext], list[TurnLifecycleContext]]:
    plans, terminal = [], []

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def plan(ctx: TurnPlanContext) -> TurnPlan:
        plans.append(ctx)
        return TurnPlan(workflow=WorkflowPlan(name=name, args={"text": "Saved answer"}, max_cost_usd=cap))

    @hook(EVENT_TURN_ENDED)
    async def ended(ctx: TurnLifecycleContext) -> None:
        terminal.append(ctx)

    @hook(EVENT_TURN_PAUSED)
    async def paused(ctx: TurnLifecycleContext) -> None:
        terminal.append(ctx)

    _publish_hooks(turn.bot, [plan, ended, paused, *extra])
    return plans, terminal


async def _start(
    turn: _Turn,
    stack: WorkflowStack,
    *,
    restrictions: TurnRestrictions | None = None,
) -> asyncio.Task[SourceFate]:
    request = _plain_request(_target())
    if restrictions is not None:
        envelope = request.response_envelope
        envelope = replace(envelope, origin=replace(envelope.origin, restrictions=restrictions))
        request = replace(request, response_envelope=envelope)
    task = asyncio.create_task(turn.runner.generate_response(request))

    def running() -> bool:
        return any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs())

    await stack.until(lambda: task.done() or running())
    assert running(), (await task, stack.store.list_runs(), turn.homeserver.bodies)
    (run,) = stack.store.list_runs()
    stack.run_id = run.run_id
    return task


async def test_reply_owned_watch_workflow_persists_restrictions_for_its_child(
    direct: tuple[_Turn, WorkflowStack],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A planned workflow derives its watch restriction from the reply, not a job or an in-memory caller."""
    turn, stack = direct
    _planner(turn)
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    observations: list[TurnRestrictions] = []

    async def observe() -> None:
        context = get_tool_runtime_context()
        assert context is not None
        observations.append(context.turn_restrictions)

    stack.child_script([Await(observe), *answer("Done.")], agent="general")
    stack.script_agents(monkeypatch, provider=pipeline_provider)
    task = await _start(turn, stack, restrictions=restrictions)
    try:
        with closing(WorkflowRunStore.from_database(stack.database, sqlite_path=stack.store.database_path)) as reopened:
            run = reopened.get_run(stack.run_id)
        assert run.job_id is None
        assert run.turn_restrictions == stack.attempt.turn_restrictions == restrictions
        assert await stack.result("@0", "agent", {"prompt": "Check CI."}) == "Done."
        assert observations == [restrictions]
    finally:
        await stack.finish_attempt("Finished.")
        await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)


async def _finish_and_read_run(
    stack: WorkflowStack,
    task: asyncio.Task[SourceFate],
    ended: list[TurnLifecycleContext],
    text: str = "Done.",
) -> RunTelemetry:
    await stack.finish_attempt(text)
    await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
    report = ended[-1].run
    assert report is not None
    return report


def _payload(turn: _Turn) -> dict[str, Any]:
    payload = next(payload for write in reversed(turn.homeserver.writes) if (payload := ai_run(write)) is not None)
    assert_no_json_floats(payload)
    if "usage" in payload:
        usage = payload["usage"]
        assert isinstance(usage["duration"], str)
        assert Decimal(usage["duration"]) >= 0
        assert "duration_ms" not in usage
        assert 0 not in usage.values()
    return payload


async def _stored_child_run(turn: _Turn, job: BackgroundJob) -> RunRecord:
    record = await read_child_run(delegation_child(job), turn.bot.config, turn.bot.runtime_paths)
    assert record is not None
    return record


async def test_parallel_and_nested_attempt_evidence_is_not_billed_to_reply(
    direct: tuple[_Turn, WorkflowStack],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel child nodes and a nested workflow contribute their exact dispatched attempts, even unpriced failures."""
    turn, stack = direct
    _, ended = _planner(turn)
    turn.bot.config.models["default"].pricing = ModelPricing(input=1, output=2)
    failure = ProviderError("No result", provider="OpenAI")
    child = stack.child_script(
        answer("First.", usage(12, 3, cache_read_tokens=2)),
        [raising(failure)],
        answer("Nested.", usage(6, 2)),
        agent="general",
    )
    stack.script_agents(monkeypatch, provider=pipeline_provider)
    task = await _start(turn, stack)
    parent = stack.run_id
    first = await stack.submit("@0", "agent", {"prompt": "First."}, {"name": "draft"})
    await stack.until(lambda: len(child.requests) == 1)
    second = await stack.submit("@1", "agent", {"prompt": "Second."})
    assert (await stack.settled(first)).state == "completed"
    assert (await stack.settled(second)).state == "failed"
    nested = await stack.submit("@2", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
    inner = await _nested(stack, parent)
    stack.run_id = inner.run_id
    assert await stack.result("@0", "agent", {"prompt": "Nested."}) == "Nested."
    jobs = [stack.node_job("@0")]
    await _report(stack, inner.run_id, "Nested result.")
    stack.run_id = parent
    assert (await stack.settled(nested)).state == "completed"
    jobs.extend((stack.node_job("@0"), stack.node_job("@1")))
    records = [await _stored_child_run(turn, job) for job in jobs]
    expected = {call.provider_attempt_id for record in records for call in record.provider_calls}
    assert len(expected) == 3
    telemetry = await _finish_and_read_run(stack, task, ended, "All done.")
    assert {call.provider_attempt_id for call in telemetry.provider_calls} == expected
    assert {call.outcome for call in telemetry.provider_calls} == {"completed", "failed"}
    assert telemetry.tokens is not None
    assert telemetry.tokens.cache_read_tokens == 2
    assert telemetry.cost_usd is None
    assert telemetry.subagents_cost_usd is not None
    priced = {call.node_name: call.cost_usd for call in telemetry.provider_calls}
    assert priced == {"draft": 0.000018, "@1": None, "@0": 0.00001}
    payload = _payload(turn)
    assert not telemetry.cost_unknown
    assert "cost_unknown" not in payload
    assert payload["cost"] == {"workflows_usd": "0.000028"}
    assert "model" not in payload
    storage = turn.runner.deps.state_writer.create_storage(stack.context.execution_identity)
    assert telemetry.run_id is not None
    assert usage_rows(storage, telemetry.run_id) == []
    config, paths = turn.bot.config, turn.bot.runtime_paths
    budget = collect_monthly_spend(config, paths, datetime.now(UTC), model_prices(config))
    assert budget.spend_usd[stack.context.requester_id] == pytest.approx(float(telemetry.subagents_cost_usd))


@pytest.mark.parametrize("unreadable", [False, True], ids=["readable", "unreadable"])
async def test_unpriced_received_grandchild_attempt_is_reported_without_granting_workflow_authority(
    direct: tuple[_Turn, WorkflowStack],
    monkeypatch: pytest.MonkeyPatch,
    unreadable: bool,
) -> None:
    """A result received through an ordinary delegation contributes evidence without relabelling its child grant."""
    turn, stack = direct
    turn.bot.config.agents["general"].tools = ["workflow", "delegate"]
    turn.bot.config.agents["general"].delegate_to = ["writer"]
    _, ended = _planner(turn)
    stack.child_script(
        calls(tool_call("run_subagent", "c1", task="Try.", agent_name="writer"), metrics=usage(2, 1)),
        answer("Finished."),
        agent="general",
    )
    stack.child_script(
        [UsageReported(usage(8, 1)), raising(ProviderError("Rejected", provider="OpenAI"))],
        agent="writer",
    )
    stack.script_agents(monkeypatch, provider=pipeline_provider)

    if unreadable:
        monkeypatch.setattr(
            agent_nodes,
            "read_child_attempt_usage",
            AsyncMock(side_effect=OSError("Child evidence could not be read")),
        )
    task = await _start(turn, stack)
    assert await stack.result("@0", "agent", {"prompt": "Use a collaborator."}) == "Finished."
    record = await _stored_child_run(turn, stack.node_job("@0"))
    assert record.metadata is not None
    [worker] = DelegationState.from_metadata(record.metadata).children
    assert worker.delegation_id in record.metadata[RECEIVED_DELEGATIONS_KEY]
    assert worker.workflow_run_id is None
    child_record = await read_child_run(worker, turn.bot.config, turn.bot.runtime_paths)
    assert child_record is not None
    [failed] = child_record.provider_calls
    report = await _finish_and_read_run(stack, task, ended, "All done.")
    expected = {call.provider_attempt_id for call in record.provider_calls}
    if not unreadable:
        expected.add(failed.provider_attempt_id)
        projected = next(
            call for call in report.provider_calls if call.provider_attempt_id == failed.provider_attempt_id
        )
        assert projected.workflow_run_id == stack.run_id
        assert projected.node_name is None
    assert {
        call.node_name for call in report.provider_calls if call.provider_attempt_id != failed.provider_attempt_id
    } == {
        "@0",
    }
    assert {call.provider_attempt_id for call in report.provider_calls} == expected


@pytest.mark.parametrize("input_tokens", [0, 10], ids=["reported-zero", "priced-at-settlement"])
async def test_workflow_settles_attempt_cost_once(
    direct: tuple[_Turn, WorkflowStack],
    monkeypatch: pytest.MonkeyPatch,
    input_tokens: int,
) -> None:
    """Known zero and priced attempts agree between the ledger and the later reply, even after a price change."""
    turn, stack = direct
    _, ended = _planner(turn)
    turn.bot.config.models["default"].pricing = ModelPricing(input=1, output=1)
    stack.child_script(answer("Done.", usage(input_tokens, 0)), agent="general")
    stack.script_agents(monkeypatch, provider=pipeline_provider)
    task = await _start(turn, stack)
    assert await stack.result("@0", "agent", {"prompt": "Work."}, {"name": "draft"}) == "Done."
    [entry] = stack.tree_usage_entries()
    [attempt] = entry["provider_calls"]
    cost = input_tokens / 1_000_000
    assert attempt.get("cost_usd") == (cost if input_tokens else None)
    assert entry["cost_usd"] == cost
    assert not stack.store.usage_summary(stack.run_id).totals["cost_unknown"]
    # A later legacy copy of the same attempt lacks node attribution and prices.
    copy = {key: value for key, value in attempt.items() if key not in {"node_name", "cost_usd"}}
    stack.store.add_usage(stack.run_id, "@1", 1, 1, 1, {"cost_usd": 0.0, "provider_calls": [copy]})
    recorded = await _finish_and_read_run(stack, task, ended)
    assert not recorded.cost_unknown
    assert recorded.subagents_cost_usd == Decimal(str(cost))
    assert "cost_unknown" not in _payload(turn)

    changed = turn.bot.config.model_copy(deep=True)
    changed.models["default"].pricing = ModelPricing(input=10, output=10)
    owner = stack.store.get_run(stack.run_id).owner
    replayed, _ = workflow_reply_summary(stack.store, owner, "reply", "session", changed)
    [call] = replayed.provider_calls
    assert (call.node_name, call.cost_usd) == ("draft", attempt.get("cost_usd"))
    assert not replayed.cost_unknown


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
async def test_workflow_reply_keeps_gemini_provisional_spend_and_redacts_node_name(
    direct: tuple[_Turn, WorkflowStack],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named: bool,
) -> None:
    """Keep the final and provisional subtotals without exposing credentials in the node name or fallback key."""
    turn, stack = direct
    _, ended = _planner(turn)
    model = priced_gemini_model()
    turn.bot.config.models["default"] = model
    turn.bot.config.agents["general"].tools = ["workflow", _ECHO_TOOL]
    provider = gemini_without_final_usage(model, tmp_path / "gemini", with_tool=True)
    install_model_providers(monkeypatch, {"default": provider})
    task = await _start(turn, stack)
    sample = "sk-inventedinventedinvented1234"
    label = f"Review api_key={sample}"
    key, meta = ("@0", {"name": label}) if named else (f"{label}@0", {})
    assert await stack.result(key, "agent", {"prompt": "Work."}, meta) == "Done."
    [entry] = stack.tree_usage_entries()
    assert entry["cost_usd"] == pytest.approx(0.12)
    assert entry["tool_calls"] == 1
    assert entry["cost_unknown"] is True
    report = await _finish_and_read_run(stack, task, ended)
    assert report.cost_unknown
    assert report.subagents_cost_usd == pytest.approx(Decimal("0.12"))
    assert [call.cost_usd for call in report.provider_calls] == [0.10, 0.02]
    assert {call.node_name for call in report.provider_calls} == {"Review api_key=***redacted***"}


async def test_direct_reply_includes_its_script_resume_but_not_an_independent_one(
    direct: tuple[_Turn, WorkflowStack],
) -> None:
    """The reply counts its script's start and resume, but not another turn taking their run."""
    turn, stack = direct
    _, ended = _planner(turn)
    task = await _start(turn, stack)
    outer = stack.run_id
    node = await stack.submit("@0", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
    inner = await _nested(stack, outer)
    stack.store.add_usage(inner.run_id, "@0", 1, 1, 1, {"cost_usd": 0.25, "tokens": {"input_tokens": 7}})
    await _report(stack, inner.run_id, "Nested result.")
    assert (await stack.settled(node)).state == "completed"

    resume = tool_args("workflow", "workflow_write", action="resume", run_id=inner.run_id)
    resumed = await stack.submit("@1", "tool", resume)
    await stack.until(lambda: stack.store.get_run(inner.run_id).state is WorkflowRunState.RUNNING)
    stack.store.add_usage(inner.run_id, "@0", 2, 1, 2, {"cost_usd": 0.125, "tokens": {"input_tokens": 11}})
    await _report(stack, inner.run_id, "Resumed by the outer script.")
    assert (await stack.settled(resumed)).state == "completed"

    async with asyncio.TaskGroup() as tasks:
        independent = tasks.create_task(stack.call("workflow_write", action="resume", run_id=inner.run_id, depth=1))
        await stack.until(lambda: stack.store.get_run(inner.run_id).state is WorkflowRunState.RUNNING)
        stack.store.add_usage(
            inner.run_id,
            "@0",
            3,
            1,
            3,
            {"cost_usd": 0.5, "cost_unknown": True, "tokens": {"input_tokens": 19}},
        )
        await _report(stack, inner.run_id, "Resumed independently.")
    assert independent.result() == "Resumed independently."

    report = await _finish_and_read_run(stack, task, ended)
    assert report.subagents_cost_usd == Decimal("0.375")
    assert report.tokens == TokenCounts(input_tokens=18)
    assert not report.cost_unknown
    payload = _payload(turn)
    assert payload["cost"] == {"workflows_usd": "0.375"}
    assert "cost_unknown" not in payload


@pytest.mark.parametrize("entry_flag", [True, False], ids=["ledger-flag", "unpriced-attempt"])
async def test_workflow_known_spend_can_be_incomplete(direct: tuple[_Turn, WorkflowStack], entry_flag: bool) -> None:
    """A positive ledger sum does not hide unknown spend from the hook or the Matrix payload."""
    turn, stack = direct
    _, ended = _planner(turn)
    task = await _start(turn, stack)
    call = ProviderCall(
        provider_attempt_id="missed",
        provider="OpenAI",
        model_id="unpriced",
        started_at=0,
        duration_ms=1,
        outcome="failed",
        tokens=TokenCounts(input_tokens=4),
    )
    entry = {"cost_unknown": True} if entry_flag else {"provider_calls": [call.to_dict()]}
    stack.store.add_usage(stack.run_id, "@0", 1, 1, 1, {"cost_usd": 0.25, **entry})
    report = await _finish_and_read_run(stack, task, ended)
    assert report.subagents_cost_usd == Decimal("0.25")
    assert report.cost_unknown is _payload(turn)["cost_unknown"] is True


async def _accept_root(stack: WorkflowStack) -> None:
    async def completed() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "Done.")

    await stack.jobs.start_spec(
        "root",
        JobSpec(tool_name="workflow", adapter={}, operation=completed),
        owner=stack.context.execution_identity,
        depth=0,
    )


@pytest.mark.parametrize(
    ("overlap", "spent_saved"),
    [
        pytest.param(True, True, id="also-spent"),
        pytest.param(False, True, id="prior-only"),
        pytest.param(True, False, id="missing-spent"),
    ],
)
async def test_received_job_does_not_count_an_attempt_twice_when_final_run_carries_it(
    direct: tuple[_Turn, WorkflowStack],
    overlap: bool,
    spent_saved: bool,
) -> None:
    """Prior usage does not authorize another turn's attempt in the same session."""
    _, stack = direct
    owner = stack.context.execution_identity
    config, paths = stack.context.config, stack.context.runtime_paths
    child = replace(job_child(), caller_agent_name=owner.agent_name, child_agent_name=owner.agent_name, run_id="final")
    identity = replace(owner, session_id=child.session_id)
    child.execution_identity = serialize_tool_execution_identity(identity)
    storage = create_session_storage(owner.agent_name, config, paths, identity)
    session = ConversationSession(session_id=child.session_id, kind="agent", owner_id=owner.agent_name)
    spent_metrics = RunMetrics(tokens=usage(11, 3).tokens)
    spent = RunRecord(
        run_id="spent",
        session_id=child.session_id,
        user_id=owner.requester_id,
        agent_id=owner.agent_name,
        status=RunStatus.cancelled,
        metrics=spent_metrics,
        tools=[ToolExecution(tool_call_id="call_1", tool_name="lookup", is_error=True)],
        provider_calls=[
            ProviderCall(
                provider_attempt_id="spent-call",
                provider="OpenAI",
                started_at=0,
                duration_ms=1,
                outcome="failed",
            ),
        ],
    )
    final = replace(
        spent,
        run_id=child.run_id,
        status=RunStatus.completed,
        metrics=RunMetrics(tokens=usage(7, 2).tokens),
        metadata=with_prior_usage(None, {spent.run_id: spent_metrics}),
        tools=[ToolExecution(tool_call_id="call_1", tool_name="lookup")],
        provider_calls=[],
    )
    if spent_saved:
        storage.save_run(session, spent, record_usage=True)
    storage.save_run(session, final, record_usage=True)

    await _accept_root(stack)
    key = WorkflowDelegationKey("root", "parent", child.delegation_id)
    binding = WorkflowChildBinding(owner.agent_name, final.run_id, json.dumps(child.execution_identity), "{}")
    initial = binding._replace(run_id=spent.run_id) if overlap else binding
    await stack.jobs.admit_workflow_child(key, initial)
    if overlap:
        await stack.jobs.note_workflow_child_attempt(key, initial, final.run_id)
    await stack.jobs.mark_workflow_child_received(key, binding, cost_unknown=False)
    config.models["default"].pricing = ModelPricing(input=1, output=2)
    provider, model_id = next(iter(model_prices(config)))
    parent = RunRecord(
        run_id="parent",
        model_provider=provider,
        model=model_id,
        metrics=RunMetrics(tokens=usage(1, 1).tokens),
        tools=[ToolExecution(tool_call_id="", tool_name="anonymous") for _ in range(2)],
    )
    runtime = agent_nodes.AgentRuntime(stack.jobs, config, paths)
    entry = await agent_nodes._spent(
        parent,
        parent.metrics,
        runtime,
        "workflow",
        root_job_id="root",
        turn_delegation_id="parent",
        node_name="node",
        evidence={parent.run_id: parent.tools or []},
    )
    counted = overlap and spent_saved
    assert entry["tokens"] == (usage(19, 6) if counted else usage(8, 3)).tokens.to_dict()
    assert entry["tools"] == (4 if counted else 3)
    assert entry["tool_errors"] == int(counted)
    assert [call["provider_attempt_id"] for call in entry["provider_calls"]] == (["spent-call"] if counted else [])
    assert entry["cost_unknown"] is (not spent_saved)


async def test_count_each_tool_execution_when_a_run_reuses_a_call_id(direct: tuple[_Turn, WorkflowStack]) -> None:
    """A read with a reused ID does not erase the run's earlier write."""
    _, stack = direct
    tools = [
        ToolExecution(tool_call_id="call_1", tool_name="write", read_only=False),
        ToolExecution(tool_call_id="call_1", tool_name="read", read_only=True),
    ]
    run = RunRecord(run_id="parent", tools=tools)
    runtime = agent_nodes.AgentRuntime(stack.jobs, stack.context.config, stack.context.runtime_paths)
    entry = await agent_nodes._spent(
        run,
        None,
        runtime,
        "workflow",
        root_job_id="root",
        turn_delegation_id="parent",
        node_name="node",
        evidence={run.run_id: tools},
    )
    assert (entry["tool_calls"], entry["mutating_tool_calls"], entry["tools"]) == (2, 1, 2)


async def test_independent_children_can_reuse_a_tool_call_id(direct: tuple[_Turn, WorkflowStack]) -> None:
    """Reused provider IDs must not collapse calls or hide the failure of a different run."""
    _, stack = direct
    owner = stack.context.execution_identity
    config, paths = stack.context.config, stack.context.runtime_paths
    await _accept_root(stack)
    for run_id, is_error in [("first", True), ("second", False)]:
        identity = replace(owner, session_id=run_id)
        storage = create_session_storage(owner.agent_name, config, paths, identity)
        session = ConversationSession(session_id=run_id, kind="agent", owner_id=owner.agent_name)
        record = RunRecord(
            run_id=run_id,
            session_id=run_id,
            user_id=owner.requester_id,
            agent_id=owner.agent_name,
            status=RunStatus.completed,
            tools=[ToolExecution(tool_call_id="call_1", tool_name="lookup", is_error=is_error)],
        )
        storage.save_run(session, record, record_usage=False)
        key = WorkflowDelegationKey("root", "parent", run_id)
        binding = WorkflowChildBinding(
            owner.agent_name,
            run_id,
            json.dumps(serialize_tool_execution_identity(identity)),
            "{}",
        )
        await stack.jobs.admit_workflow_child(key, binding)
        await stack.jobs.mark_workflow_child_received(key, binding, cost_unknown=False)
    parent = RunRecord(
        run_id="parent",
        tools=[ToolExecution(tool_call_id="delegate", tool_name="run_subagent")],
    )
    runtime = agent_nodes.AgentRuntime(stack.jobs, config, paths)
    entry = await agent_nodes._spent(
        parent,
        None,
        runtime,
        "workflow",
        root_job_id="root",
        turn_delegation_id="parent",
        node_name="node",
        evidence={parent.run_id: parent.tools or []},
    )
    assert entry["tools"] == 3
    assert entry["tool_errors"] == 1


async def test_exhausted_empty_subagent_retry_counts_both_attempts(
    direct: tuple[_Turn, WorkflowStack],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The final empty attempt counts even though neither child attempt is replayable."""
    turn, stack = direct
    config = turn.bot.config
    config.agents["general"].tools = ["workflow", "delegate"]
    config.agents["general"].delegate_to = ["writer"]
    config.models["default"].pricing = ModelPricing(input=1, output=2)
    _, ended = _planner(turn)
    stack.child_script(
        calls(tool_call("run_subagent", "delegate", agent_name="writer", task="Try to answer."), metrics=usage(2, 1)),
        answer("Done.", usage(3, 1)),
        agent="general",
    )
    stack.child_script(answer("", usage(5, 1)), answer("", usage(7, 1)), agent="writer")
    stack.script_agents(monkeypatch, provider=pipeline_provider)
    task = await _start(turn, stack)

    assert await stack.result("@0", "agent", {"prompt": "Delegate the question."}) == "Done."
    report = await _finish_and_read_run(stack, task, ended)

    assert report.tokens == usage(17, 4).tokens
    assert len(report.provider_calls) == 4
    assert sorted(call.tokens.input_tokens for call in report.provider_calls if call.tokens is not None) == [2, 3, 5, 7]
    assert report.cost_unknown is False


async def test_consecutive_subagent_turns_and_retry_are_counted_once(
    direct: tuple[_Turn, WorkflowStack],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Follow-ups reuse the session, not delegation provenance; a retried attempt keeps its own evidence."""
    turn, stack = direct
    config = turn.bot.config
    config.agents["general"].tools = ["workflow", "delegate"]
    config.agents["general"].delegate_to = ["writer"]
    config.models["default"].pricing = ModelPricing(input=1, output=2)
    _, ended = _planner(turn)
    followup = tool_call("continue_subagent", "next", message="Next turn.")

    async def bind_handle() -> None:
        job = stack.node_job("@0")
        [first] = await stack.jobs.received_workflow_children(job.job_id, delegation_child(job).delegation_id)
        followup["function"]["arguments"] = json.dumps({"subagent_id": first.delegation_id, "message": "Next turn."})

    stack.child_script(
        calls(tool_call("run_subagent", "first", agent_name="writer", task="First turn."), metrics=usage(2, 1)),
        [Await(bind_handle), *calls(followup, metrics=usage(3, 1))],
        answer("Done.", usage(4, 1)),
        agent="general",
    )
    stack.child_script(
        answer("", usage(5, 1)),
        answer("First result.", usage(7, 1)),
        answer("Second result.", usage(11, 1)),
        agent="writer",
    )
    stack.script_agents(monkeypatch, provider=pipeline_provider)
    task = await _start(turn, stack)
    assert await stack.result("@0", "agent", {"prompt": "Delegate twice."}) == "Done."
    job = stack.node_job("@0")
    children = await stack.jobs.received_workflow_children(job.job_id, delegation_child(job).delegation_id)
    assert len(children) == 2
    assert len({child.binding.execution_identity_json for child in children}) == 1
    assert sorted(len(child.spent_run_ids) for child in children) == [0, 1]
    [entry] = [entry for entry in stack.tree_usage_entries() if "provider_calls" in entry]
    assert (entry["tokens"], entry["tools"], len(entry["provider_calls"])) == (usage(32, 6).tokens.to_dict(), 2, 6)
    report = await _finish_and_read_run(stack, task, ended)
    assert report.tokens == usage(32, 6).tokens
    assert entry["cost_unknown"] is report.cost_unknown is False


@pytest.mark.parametrize("legacy", [False, True], ids=["tracked", "legacy"])
async def test_workflow_settlement_ignores_run_metadata_descendants(
    direct: tuple[_Turn, WorkflowStack],
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
) -> None:
    """Even a real job and a readable child from another parent cannot enter this parent's telemetry."""
    turn, stack = direct
    turn.bot.config.models["default"].pricing = ModelPricing(input=1, output=2)
    _, ended = _planner(turn)
    stack.child_script(
        calls(tool_call("thread_model", "read", action="get"), metrics=usage(100, 1)),
        answer("Other parent.", usage(200, 1)),
        answer("Own answer.", usage(3, 1)),
        agent="general",
    )
    turn.bot.config.agents["general"].tools = ["workflow", "thread_model"]
    stack.script_agents(monkeypatch, provider=pipeline_provider)
    task = await _start(turn, stack)
    assert await stack.result("@0", "agent", {"prompt": "Other parent."}) == "Other parent."
    assert await stack.result("@1", "agent", {"prompt": "Own answer."}) == "Own answer."
    job, other_job = stack.node_job("@1"), stack.node_job("@0")
    own, other = delegation_child(job), delegation_child(other_job)
    other_run = await _stored_child_run(turn, other_job)
    assert other_run.tools
    assert other_run.provider_calls
    binding = WorkflowChildBinding(
        other.child_agent_name,
        other.run_id,
        json.dumps(other.execution_identity),
        json.dumps(other.storage_bindings),
    )
    for key in (
        WorkflowDelegationKey(job.job_id, other.delegation_id, other.delegation_id),
        WorkflowDelegationKey(other_job.job_id, own.delegation_id, other.delegation_id),
    ):
        await stack.jobs.admit_workflow_child(key, binding)
        await stack.jobs.mark_workflow_child_received(key, binding, cost_unknown=False)
    if legacy:
        key = WorkflowDelegationKey(job.job_id, own.delegation_id, other.delegation_id)
        await stack.jobs.admit_workflow_child(key, binding)
        await stack.jobs.mark_workflow_child_received(key, binding, cost_unknown=False)

    async def read(
        child: DelegationChild | DirectChildRun,
        config: Config,
        paths: RuntimePaths,
        *,
        tool_evidence: ChildToolEvidence | None = None,
    ) -> RunRecord | None:
        run = await read_child_run(child, config, paths, tool_evidence=tool_evidence)
        if run is None or run.run_id != own.run_id:
            return run
        return replace(
            run,
            metadata={
                **(run.metadata or {}),
                DIRECT_CHILD_RUNS_KEY: {
                    other.run_id: {
                        "run_id": other.run_id,
                        "execution_identity": other.execution_identity,
                        "storage_bindings": other.storage_bindings,
                    },
                },
                DELEGATION_STATE_KEY: DelegationState(children=[other]).to_dict(),
                RECEIVED_DELEGATIONS_KEY: [other.delegation_id],
                **receipts_metadata({other.delegation_id: 10.0}),
            },
        )

    with monkeypatch.context() as patch:
        patch.setattr(agent_nodes, "read_child_run", read)
        if legacy:
            job = replace(
                job,
                adapter={key: value for key, value in job.adapter.items() if key != WORKFLOW_PROVENANCE_VERSION_KEY},
            )
        reading, nodes = stack.status(stack.run_id)
        node = next(node for node in nodes if node.key == "@1")
        _, [(_, _, entry)] = await agent_nodes._job_outcome(
            job,
            agent_nodes.AgentRuntime(stack.jobs, turn.bot.config, turn.bot.runtime_paths),
            reading,
            node,
        )
    assert (entry["tokens"], entry["tools"], entry["cost_unknown"]) == (usage(3, 1).tokens.to_dict(), 0, legacy)
    assert len(entry["provider_calls"]) == 1
    assert entry["provider_calls"][0]["provider_attempt_id"] not in {
        call.provider_attempt_id for call in other_run.provider_calls
    }
    await _finish_and_read_run(stack, task, ended)


@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_workflow_agent_accounts_for_its_direct_cli_delegation(
    direct: tuple[_Turn, WorkflowStack],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI's direct child has no job or inline wait, but contributes its stored provider evidence once."""
    turn, stack = direct
    turn.bot.config.agents["general"].tools = ["workflow", "delegate", "shell"]
    turn.bot.config.agents["general"].delegate_to = ["writer"]
    turn.bot.config.models["default"].pricing = ModelPricing(input=1, output=2)
    _, ended = _planner(turn)

    receipts = []

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        owner = shell_cli_owner(turn.bot.orchestrator.agent_cli_registry)
        call_id = uuid4()
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                toolkit="delegate",
                function="run_subagent",
                arguments={"agent_name": "writer", "task": "Gather evidence.", "title": "Gather evidence"},
                call_id=call_id,
            ),
        )
        receipt = await settled_receipt(owner, str(call_id))
        receipts.append(receipt)
        assert "Evidence returned." in str(receipt["outcome"])
        return str(receipt["outcome"])

    install_scripted_shell(monkeypatch, run_shell_command)
    stack.child_script(
        calls(tool_call("bash", "b1", command="delegate"), metrics=usage(2, 1)),
        answer("Finished.", usage(3, 1)),
        agent="general",
    )
    leaf = stack.child_script(answer("Evidence returned.", usage(8, 1)), agent="writer")
    stack.script_agents(monkeypatch, provider=pipeline_provider)
    task = await _start(turn, stack)
    assert await stack.result("@0", "agent", {"prompt": "Delegate work.", "minimal": True}) == "Finished."
    record = await _stored_child_run(turn, stack.node_job("@0"))
    assert record.metadata is not None
    assert DelegationState.from_metadata(record.metadata).children == []
    (receipt,) = receipts
    assert receipt["status"] == "completed", receipt
    assert len(leaf.requests) == 1
    assert DIRECT_CHILD_RUNS_KEY in record.metadata, record.metadata
    [ref] = record.metadata[DIRECT_CHILD_RUNS_KEY].values()
    assert "workflow_run_id" not in ref
    job = stack.node_job("@0")
    [primary] = await stack.jobs.received_workflow_children(job.job_id, delegation_child(job).delegation_id)
    assert primary.binding.run_id == ref["run_id"]
    delegated = await read_child_run(ref, turn.bot.config, turn.bot.runtime_paths)
    assert delegated is not None
    [call] = delegated.provider_calls
    assert call.workflow_run_id is None
    expected = {call.provider_attempt_id, *(item.provider_attempt_id for item in record.provider_calls)}
    [usage_entry] = [entry for entry in stack.tree_usage_entries() if "provider_calls" in entry]
    assert {item["provider_attempt_id"] for item in usage_entry["provider_calls"]} == expected
    assert usage_entry["tokens"]["input_tokens"] == 13
    report = await _finish_and_read_run(stack, task, ended)
    projected = {item.provider_attempt_id: item.cost_usd for item in report.provider_calls}
    assert projected.keys() == expected
    assert projected[call.provider_attempt_id] == 0.00001
    assert not report.cost_unknown
    assert report.tokens == usage(13, 3).tokens
    config, paths = turn.bot.config, turn.bot.runtime_paths
    spend = collect_monthly_spend(config, paths, datetime.now(UTC), model_prices(config))
    assert spend.spend_usd[stack.context.requester_id] == pytest.approx(0.000019)
    assert report.subagents_cost_usd == Decimal("0.000019")
