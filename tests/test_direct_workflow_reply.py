"""Direct workflow replies through the claimed reply lifecycle and durable workflow engine."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio

from mindroom.agent_modes import set_agent_mode
from mindroom.budgets.pricing import model_prices
from mindroom.budgets.spend import collect_monthly_spend
from mindroom.cancellation import request_task_cancel
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import AI_RUN_METADATA_KEY, MATRIX_RESPONSE_EVENT_ID_METADATA_KEY
from mindroom.delegation.background import delegation_child
from mindroom.delegation.cost import RECEIVED_DELEGATIONS_KEY
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.state import DelegationState
from mindroom.hooks import (
    EVENT_MESSAGE_BEFORE_RESPONSE,
    EVENT_REACTION_RECEIVED,
    EVENT_TOOL_BEFORE_CALL,
    EVENT_TURN_ENDED,
    EVENT_TURN_PAUSED,
    EVENT_TURN_RESOLVE_PLAN,
    HookRegistry,
    TurnOutcome,
    TurnPlan,
    WorkflowPlan,
    emit_turn_plan,
    hook,
)
from mindroom.llm.errors import ProviderError
from mindroom.matrix.event_types import WORKFLOW_RUN_CONTENT_KEY
from mindroom.matrix.visible_body import visible_content_from_content
from mindroom.participation import ParticipationGate
from mindroom.reply_lifecycle import ReplyState
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.script_runs import manager
from mindroom.script_runs.store import ScriptRunStore
from mindroom.tool_jobs.instances import tool_job_instance
from mindroom.turn_model import TurnModel
from mindroom.turn_plan import resolve_turn_plan
from mindroom.workflow_runs.answers import answer_question
from mindroom.workflow_runs.models import WorkflowRunState
from mindroom.workflow_runs.recovery import recover_runs
from mindroom.workflow_runs.saved import save_source
from mindroom.workflow_runs.view import RunViews
from tests.bot_helpers import _hook_plugin
from tests.conftest import SETTLE_TIMEOUT_SECONDS
from tests.delegation_helpers import ScriptedAgents
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.providers.golden_support import pipeline_provider
from tests.response_runner_helpers import _plain_request, _target
from tests.scripted_agent_helpers import raising
from tests.test_reply_endings_characterization import _silent_schedule, _stop, _turn
from tests.test_turn_lifecycle_events import _publish_hooks
from tests.test_turn_rerun import _emit, _original
from tests.test_turn_resolve_plan import _context
from tests.test_workflow_local_integration import local_stack  # noqa: F401 - pytest fixture
from tests.test_workflow_nested import _nested, _report, _settled
from tests.usage_helpers import usage_rows
from tests.workflow_helpers import tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import Any

    from mindroom.hooks import (
        BeforeResponseContext,
        ReactionReceivedContext,
        ToolBeforeCallContext,
        TurnLifecycleContext,
        TurnPlanContext,
    )
    from mindroom.response_sources import SourceFate
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.test_reply_endings_characterization import _Turn
    from tests.test_workflow_local_integration import LocalWorkflowStack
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
async def direct(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[_Turn, WorkflowStack]]:
    """Use the real reply, job and workflow stores; tests play the workflow process over its existing gateway seam."""
    monkeypatch.setattr(manager, "background_script_supervision_supported", lambda: True)
    turn = await _turn(tmp_path / "bot", monkeypatch, streaming=True, scripts={"default": []}, tools=("workflow",))
    with workflow_stack(tmp_path / "workflow") as stack:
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
) -> tuple[list[TurnPlanContext], list[TurnLifecycleContext]]:
    plans, terminal = [], []

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def plan(ctx: TurnPlanContext) -> TurnPlan:
        plans.append(ctx)
        return TurnPlan(workflow=WorkflowPlan(name="report", args={"text": "Saved answer"}, max_cost_usd=cap))

    @hook(EVENT_TURN_ENDED)
    @hook(EVENT_TURN_PAUSED)
    async def observe(ctx: TurnLifecycleContext) -> None:
        terminal.append(ctx)

    _publish_hooks(turn.bot, [plan, observe, *extra])
    return plans, terminal


async def _start(turn: _Turn, stack: WorkflowStack) -> asyncio.Task[SourceFate]:
    task = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))

    def running() -> bool:
        return any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs())

    await stack.until(lambda: task.done() or running())
    assert running(), (await task, stack.store.list_runs(), turn.homeserver.bodies)
    (run,) = stack.store.list_runs()
    stack.run_id = run.run_id
    return task


def _payload(turn: _Turn) -> dict[str, Any]:
    return visible_content_from_content(turn.homeserver.writes[-1])[AI_RUN_METADATA_KEY]


@pytest.mark.skipif(
    not manager.background_script_supervision_supported(),
    reason="Local execution requires process supervision",
)
async def test_saved_workflow_creates_one_reply_and_an_independent_graph_card(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    local_stack: LocalWorkflowStack,  # noqa: F811 - pytest fixture
) -> None:
    """An actual saved Python process receives JSON and ends in a linked no-model session record."""
    turn = await _turn(tmp_path / "bot", monkeypatch, streaming=True, scripts={"default": []}, tools=("workflow",))
    local_stack.script_store = ScriptRunStore(turn.bot.runtime_paths)
    local_stack.scripts.store = local_stack.broker.store = local_stack.script_store
    context = _wire(turn, local_stack)
    plans, ended = _planner(turn)
    views = RunViews(
        local_stack.engine,
        client=lambda _: turn.bot.client,
        homeserver_url="http://localhost",
        live_frames=lambda: False,
    )
    views.start()
    try:
        await turn.runner.generate_response(_plain_request(_target()))
        (run,) = local_stack.store.list_runs()
        assert run.state == WorkflowRunState.COMPLETED, (run.state, run.error)
        await views.show(run.run_id)
    finally:
        await views.close()
    assert [ctx.available_workflows for ctx in plans] == [("report",)]
    assert turn.models["default"].requests == []
    cards = [visible_content_from_content(write) for write in turn.homeserver.writes]
    card = next(content for content in reversed(cards) if WORKFLOW_RUN_CONTENT_KEY in content)
    assert card["msgtype"] == "m.notice"
    assert "graph" in card[WORKFLOW_RUN_CONTENT_KEY]
    (record,) = turn.agent_runs()
    assert record.model is record.model_name is record.metrics is None
    assert record.metadata is not None
    assert record.metadata["workflow_run_id"] == run.run_id
    assert record.metadata[MATRIX_RESPONSE_EVENT_ID_METADATA_KEY] == (await turn.reply()).event_id
    assert [m.role for m in record.messages] == ["user", "assistant"]
    assert record.content == "Saved answer"
    assert ended[-1].run is not None
    assert ended[-1].run.provider_calls == ()
    storage = turn.runner.deps.state_writer.create_storage(context.execution_identity)
    assert usage_rows(storage, record.run_id) == []


@pytest.mark.parametrize("refusal", ["approval", "veto", "jobs", "tool"])
async def test_start_boundary_never_runs_a_refused_workflow(direct: tuple[_Turn, WorkflowStack], refusal: str) -> None:
    """A selected workflow cannot evade the start gate, and absent discovery falls through to a model plan."""
    turn, stack = direct
    config = turn.bot.config
    if refusal == "approval":
        config.tool_approval = ToolApprovalConfig(
            rules=[
                ApprovalRuleConfig(
                    match="workflow_write",
                    arguments={"action": "start"},
                    action="require_approval",
                ),
            ],
        )
    if refusal == "tool":
        config.agents["general"].tools = []
    if refusal == "jobs":
        instance = tool_job_instance(stack.context.runtime_paths)
        assert instance is not None
        instance.settings.enabled = False

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def veto(ctx: ToolBeforeCallContext) -> None:
        if refusal == "veto":
            assert ctx.arguments["action"] == "start"
            ctx.decline("Denied by policy.")

    plans, ended = _planner(turn, veto)
    if refusal in ("jobs", "tool"):
        turn.models["default"].turns.append(answer("Normal reply"))
    await turn.runner.generate_response(_plain_request(_target()))
    assert stack.store.list_runs() == []
    if refusal in ("jobs", "tool"):
        assert plans[0].available_workflows == ()
        assert turn.homeserver.bodies[-1] == "Normal reply"
    else:
        assert ended[-1].outcome is TurnOutcome.FAILED
        assert turn.models["default"].requests == []
        assert _payload(turn)["status"] == "error"
        assert "model" not in _payload(turn)


@pytest.mark.parametrize("bad", ["model", "mode", "unknown", "nan", "large", "cost"])
async def test_entire_invalid_proposal_falls_through_and_args_are_snapshotted(tmp_path: Path, bad: str) -> None:
    """The next planner owns every field; its accepted JSON is detached from the original containers."""
    plans = {
        "model": TurnPlan(model_name="default", workflow=WorkflowPlan(name="good")),
        "mode": TurnPlan(agent_mode="standard", workflow=WorkflowPlan(name="good")),
        "unknown": TurnPlan(workflow=WorkflowPlan(name="unknown")),
        "nan": TurnPlan(workflow=WorkflowPlan(name="good", args={"n": float("nan")})),
        "large": TurnPlan(workflow=WorkflowPlan(name="good", args={"s": "é" * 65536})),
        "cost": TurnPlan(workflow=WorkflowPlan(name="good", max_cost_usd=0)),
    }
    args = {"nested": [1]}

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=1)
    async def first(_ctx: TurnPlanContext) -> TurnPlan:
        return plans[bad]

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=2)
    async def second(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan(workflow=WorkflowPlan(name="good", args=args))

    registry = HookRegistry.from_plugins([_hook_plugin("plans", [first, second])])
    accepted = await emit_turn_plan(registry, replace(_context(tmp_path), available_workflows=("good",)))
    args["nested"].append(2)
    assert accepted == (TurnPlan(workflow=WorkflowPlan(name="good", args={"nested": [1]})), "plans")


async def test_waiting_question_stays_inside_the_cancellable_reply(direct: tuple[_Turn, WorkflowStack]) -> None:
    """A workflow question can be answered without first releasing the agent's reply lock."""
    turn, stack = direct
    _, ended = _planner(turn)
    views = RunViews(
        stack.engine,
        client=lambda _: turn.bot.client,
        homeserver_url="http://localhost",
        live_frames=lambda: False,
    )
    views.start()
    try:
        task = await _start(turn, stack)
        receipt = await stack.submit("@0", "ask", {"text": "Proceed?", "options": ["Yes", "No"]})
        assert receipt.state == "waiting"
        assert not task.done()
        node = stack.store.node_by_id(stack.run_id, receipt.id)
        assert node is not None
        run = stack.store.get_run(stack.run_id)
        assert (
            await answer_question(
                stack.engine,
                run_id=run.run_id,
                node_id=receipt.id,
                sender=stack.context.requester_id,
                room_id=run.room_id,
                thread_id=run.thread_root_event_id,
                card_event_id=node.links["event_id"],
                option="Yes",
                text=None,
            )
            == "accepted"
        )
        await stack.finish_attempt((await _settled(stack, receipt)).result)
        await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
    finally:
        await views.close()
    assert [ctx.event_name for ctx in ended] == [EVENT_TURN_ENDED]
    assert "Yes" in turn.homeserver.bodies


@pytest.mark.parametrize("stop", ["cost-cap", "user"])
async def test_workflow_partial_spend_survives_stop_or_cost_failure(
    direct: tuple[_Turn, WorkflowStack],
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """The last waiter reconciles children on Stop; the cost cap is instead a failed reply with known child spend."""
    turn, stack = direct
    needs_stop = stop == "user"
    _, ended = _planner(turn, cap=None if needs_stop else 0.00001)
    turn.bot.config.models["default"].pricing = ModelPricing(input=1, output=2)
    child = stack.child_script(answer("Child.", usage(11, 3)), [Await(asyncio.Event().wait)], agent="general")
    stack.script_agents(monkeypatch)
    ScriptedAgents({"general": pipeline_provider(child)}).install(monkeypatch)
    task = await _start(turn, stack)
    receipt = await stack.submit("@0", "agent", {"prompt": "Work."})
    done = await _settled(stack, receipt)
    assert done.result == "Child.", done
    if needs_stop:
        await stack.until(lambda: stack.store.usage_summary(stack.run_id).totals["input_tokens"] == 11)
        await stack.submit("@1", "agent", {"prompt": "Wait."})
        await stack.until(lambda: len(child.requests) == 2)
        assert await _stop(turn)
    await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
    assert ended[-1].outcome is (TurnOutcome.CANCELLED if needs_stop else TurnOutcome.FAILED)
    summary = ended[-1].run
    assert summary is not None
    assert summary.subagents_cost_usd == Decimal("0.000017")
    assert len(summary.provider_calls) == (2 if needs_stop else 1)
    assert "model" not in _payload(turn)
    assert stack.store.get_run(stack.run_id).state is not WorkflowRunState.RUNNING
    if needs_stop:
        assert stack.node_job("@1").status == "cancelled"


async def test_replay_joins_saved_run_before_plugins_and_never_reads_changed_file(
    direct: tuple[_Turn, WorkflowStack],
) -> None:
    """A crash between completion and delivery reuses both the reservation and the no-model record."""
    turn, stack = direct
    ready = asyncio.Event()

    @hook(EVENT_MESSAGE_BEFORE_RESPONSE)
    async def before(_ctx: BeforeResponseContext) -> None:
        if not ready.is_set():
            ready.set()
            await asyncio.Event().wait()

    plans, _ = _planner(turn, before)
    task = await _start(turn, stack)
    await stack.finish_attempt("Saved answer")
    await asyncio.wait_for(ready.wait(), SETTLE_TIMEOUT_SECONDS)
    request_task_cancel(task, process_shutdown=True)
    with pytest.raises(asyncio.CancelledError):
        await task
    (stack.context.agent_workspace_root() / "workflows" / "report.py").unlink()
    turn.bot._reply_runtime.generation += "-replacement"
    await turn.bot._reply_runtime.start()
    await turn.runner.generate_response(_plain_request(_target()))
    assert len(plans) == 1
    assert len(stack.scripts.launched) == 1
    assert (await turn.reply()).state is ReplyState.COMPLETED
    assert turn.homeserver.bodies.count("Saved answer") == 1
    assert len(turn.agent_runs()) == 1


async def test_orphan_reply_reservation_never_starts_in_recovery(direct: tuple[_Turn, WorkflowStack]) -> None:
    """The maintenance pass cannot launch a reply's reservation as unattended background work."""
    _, stack = direct
    orphan = stack.reserve(_SOURCE, {"text": "answer"}, owner="turn:reply:delivery")
    assert await recover_runs(stack.engine, lambda _: "absent", lambda _: asyncio.Lock()) == []
    assert stack.store.get_run(orphan.run_id).state is WorkflowRunState.INTERRUPTED
    assert stack.scripts.launched == []


@pytest.mark.parametrize("gate", ["model", "mode", "media", "edit", "rerun", "contact", "quiet", "participation"])
async def test_ineligible_turn_does_not_discover_or_accept_workflow(
    direct: tuple[_Turn, WorkflowStack],
    gate: str,
) -> None:
    """Workflow plans never bypass explicit pins, lose media, or replay side effects on an edit or rerun."""
    turn, stack = direct
    plan_contexts: list[TurnPlanContext] = []

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=100)
    async def first(ctx: TurnPlanContext) -> TurnPlan:
        plan_contexts.append(ctx)
        return TurnPlan(workflow=WorkflowPlan(name="report"))

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=200)
    async def second(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan(model_name="default", routing_metadata={"normal": True})

    _publish_hooks(turn.bot, [first, second])
    runtime = turn.runner.deps.tool_runtime
    request = _plain_request(_target())
    identity = stack.context.execution_identity
    config, paths = stack.context.config, stack.context.runtime_paths
    if gate == "mode":
        storage = resolve_agent_storage("general", config, paths, identity)
        set_agent_mode(paths, storage.state_root, "general", request.response_envelope.target.session_id, "standard")
    elif gate == "media":
        request = replace(request, attachment_ids=["attachment"])
    elif gate == "edit":
        request = replace(request, edit_regeneration=True)
    elif gate == "rerun":
        request = replace(request, rerun_of_event_id="$earlier")
    elif gate == "contact":
        request = replace(request, contact=(object(), "general"))  # type: ignore[arg-type]
    elif gate == "quiet":
        request = _silent_schedule(request)
    participation = ParticipationGate(instructions="Decide.") if gate == "participation" else None
    _, _, metadata, workflow = await resolve_turn_plan(
        runtime,
        request,
        TurnModel("default", "default", None, gate == "model"),
        identity,
        allow_workflows=participation is None or participation.approved,
    )
    assert workflow is None
    if gate == "contact":
        assert plan_contexts == []
    else:
        assert metadata == {"turn-events": {"normal": True}}
        assert [ctx.available_workflows for ctx in plan_contexts] == [()]


async def test_rerun_of_workflow_reply_uses_only_the_requested_model(direct: tuple[_Turn, WorkflowStack]) -> None:
    """An authorized reaction rerun runs one model, not the completed workflow a second time."""
    turn, stack = direct
    turn.bot.config.models["other"] = ModelConfig(provider="openai", id="another-model")
    turn.models["default"].turns.append(answer("Model reply."))
    turn.models["other"] = turn.models["default"]
    rerun = asyncio.Event()

    @hook(EVENT_REACTION_RECEIVED)
    async def react(ctx: ReactionReceivedContext) -> None:
        assert (await ctx.request_rerun(model_name="other")).accepted
        rerun.set()

    plans, _ = _planner(turn, react)
    original = asyncio.create_task(_original(turn))
    await stack.until(lambda: any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs()))
    stack.run_id = stack.store.list_runs()[0].run_id
    await stack.finish_attempt("Saved answer")
    await _emit(turn.bot, await original)
    await asyncio.wait_for(rerun.wait(), SETTLE_TIMEOUT_SECONDS)
    await stack.until(lambda: "Model reply." in turn.homeserver.bodies)
    assert len(plans) == len(stack.scripts.launched) == len(turn.models["other"].requests) == 1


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
    stack.script_agents(monkeypatch)
    ScriptedAgents({"general": pipeline_provider(child)}).install(monkeypatch)
    task = await _start(turn, stack)
    parent = stack.run_id
    first = await stack.submit("@0", "agent", {"prompt": "First."})
    await stack.until(lambda: len(child.requests) == 1)
    second = await stack.submit("@1", "agent", {"prompt": "Second."})
    assert (await _settled(stack, first)).state == "completed"
    assert (await _settled(stack, second)).state == "failed"
    nested = await stack.submit("@2", "tool", tool_args("workflow", "workflow_write", action="start", source=_SOURCE))
    inner = await _nested(stack, parent)
    stack.run_id = inner.run_id
    assert await stack.result("@0", "agent", {"prompt": "Nested."}) == "Nested."
    jobs = [stack.node_job("@0")]
    await _report(stack, inner.run_id, "Nested result.")
    stack.run_id = parent
    assert (await _settled(stack, nested)).state == "completed"
    jobs.extend((stack.node_job("@0"), stack.node_job("@1")))
    records = [await read_child_run(delegation_child(job), turn.bot.config, turn.bot.runtime_paths) for job in jobs]
    expected = {call.provider_attempt_id for record in records if record for call in record.provider_calls}
    assert len(expected) == 3
    await stack.finish_attempt("All done.")
    await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
    telemetry = ended[-1].run
    assert telemetry is not None
    assert {call.provider_attempt_id for call in telemetry.provider_calls} == expected
    assert {call.outcome for call in telemetry.provider_calls} == {"completed", "failed"}
    assert telemetry.tokens is not None
    assert telemetry.tokens.cache_read_tokens == 2
    assert telemetry.cost_usd is None
    assert telemetry.subagents_cost_usd is not None
    payload = _payload(turn)
    assert payload["cost_unknown"]
    assert "usd" not in payload["cost"]
    assert "model" not in payload
    storage = turn.runner.deps.state_writer.create_storage(stack.context.execution_identity)
    assert telemetry.run_id is not None
    assert usage_rows(storage, telemetry.run_id) == []
    config, paths = turn.bot.config, turn.bot.runtime_paths
    budget = collect_monthly_spend(config, paths, datetime.now(UTC), model_prices(config))
    assert budget.spend_usd[stack.context.requester_id] == pytest.approx(float(telemetry.subagents_cost_usd))


async def test_unpriced_received_grandchild_attempt_is_reported_without_granting_workflow_authority(
    direct: tuple[_Turn, WorkflowStack],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result received through an ordinary delegation contributes evidence without relabelling its child grant."""
    turn, stack = direct
    turn.bot.config.agents["general"].tools = ["workflow", "delegate"]
    turn.bot.config.agents["general"].delegate_to = ["writer"]
    _, ended = _planner(turn)
    parent = stack.child_script(
        calls(tool_call("run_subagent", "c1", task="Try.", agent_name="writer"), metrics=usage(2, 1)),
        answer("Finished."),
        agent="general",
    )
    grandchild = stack.child_script([raising(ProviderError("Rejected", provider="OpenAI"))], agent="writer")
    stack.script_agents(monkeypatch)
    ScriptedAgents({"general": pipeline_provider(parent), "writer": pipeline_provider(grandchild)}).install(monkeypatch)
    task = await _start(turn, stack)
    assert await stack.result("@0", "agent", {"prompt": "Use a collaborator."}) == "Finished."
    record = await read_child_run(delegation_child(stack.node_job("@0")), turn.bot.config, turn.bot.runtime_paths)
    assert record is not None
    assert record.metadata is not None
    [worker] = DelegationState.from_metadata(record.metadata).children
    assert worker.delegation_id in record.metadata[RECEIVED_DELEGATIONS_KEY]
    assert worker.workflow_run_id is None
    child_record = await read_child_run(worker, turn.bot.config, turn.bot.runtime_paths)
    assert child_record is not None
    [failed] = child_record.provider_calls
    await stack.finish_attempt("All done.")
    await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
    report = ended[-1].run
    assert report is not None
    assert {call.provider_attempt_id for call in report.provider_calls} == {
        failed.provider_attempt_id,
        *(call.provider_attempt_id for call in record.provider_calls),
    }
    projected = next(call for call in report.provider_calls if call.provider_attempt_id == failed.provider_attempt_id)
    assert projected.workflow_run_id == stack.run_id
