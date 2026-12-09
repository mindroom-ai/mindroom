"""Direct workflow replies through the claimed reply lifecycle and durable workflow engine."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from decimal import Decimal
from typing import TYPE_CHECKING

import pytest

from mindroom.cancellation import request_task_cancel
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.models import ModelConfig, ModelPricing, ToolConfigEntry
from mindroom.constants import MATRIX_RESPONSE_EVENT_ID_METADATA_KEY, TURN_RESTRICTIONS_KEY
from mindroom.history.interrupted_replay import is_interrupted_replay_run
from mindroom.history.request_messages import scope_history_messages
from mindroom.history.run_visibility import replays_in_scope
from mindroom.history.storage import remove_history_of_redacted_events
from mindroom.hooks.context import ToolAfterCallContext, ToolBeforeCallContext, ToolEnvironmentContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import (
    EVENT_MESSAGE_BEFORE_RESPONSE,
    EVENT_REACTION_RECEIVED,
    EVENT_TOOL_AFTER_CALL,
    EVENT_TOOL_BEFORE_CALL,
    EVENT_TOOL_ENVIRONMENT,
    EVENT_TURN_ENDED,
    TurnOutcome,
)
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.matrix.event_types import WORKFLOW_RUN_CONTENT_KEY
from mindroom.matrix.visible_body import visible_content_from_content
from mindroom.owner_run_options import OwnerRun, OwnerRunOption, restore_owner_run
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.reply_lifecycle import ReplyState, SpanKind
from mindroom.script_runs.manager import ScriptRuntimeNotReadyError
from mindroom.script_runs.reasons import RUNTIME_SHUTDOWN
from mindroom.script_runs.store import ScriptRunStore
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_jobs.instances import tool_job_instance
from mindroom.tool_system.tool_hooks import dispatch_external_tool_hooks
from mindroom.turn_record import SourceDisposition
from mindroom.turn_restrictions import NO_TOOLS_DENIAL_MESSAGE, TurnRestrictions
from mindroom.workflow_runs import start as workflow_start
from mindroom.workflow_runs.answers import answer_question
from mindroom.workflow_runs.models import WorkflowRunState
from mindroom.workflow_runs.saved import save_source
from mindroom.workflow_runs.start import authorize_direct_start
from mindroom.workflow_runs.store import WorkflowRunStoreError
from mindroom.workflow_runs.view import RunViews
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.providers.golden_support import pipeline_provider
from tests.response_runner_helpers import _plain_request, _target
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_mocks import install_model_providers
from tests.test_reply_endings_characterization import _stop, _turn
from tests.test_turn_rerun import _emit, _original
from tests.test_workflow_direct_accounting import _SOURCE, _payload, _planner, _start, _wire, direct  # noqa: F401
from tests.test_workflow_local_integration import local_stack  # noqa: F401 - pytest fixture
from tests.usage_helpers import usage_rows

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from mindroom.config.models import ToolDeferMode
    from mindroom.hooks.context import BeforeResponseContext, ReactionReceivedContext
    from mindroom.reply_turn.request import ResponseRequest
    from tests.test_reply_endings_characterization import _Turn
    from tests.test_workflow_local_integration import LocalWorkflowStack
    from tests.workflow_helpers import WorkflowStack

pytestmark = pytest.mark.asyncio


def _tool_hooks(events: list[ToolBeforeCallContext | ToolAfterCallContext], *, veto: str = "") -> tuple[object, object]:
    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "workflow_write":
            events.append(ctx)
            if veto:
                ctx.decline(veto)

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        if ctx.tool_name == "workflow_write":
            events.append(ctx)

    return before, after


def _after_start(events: list[ToolBeforeCallContext | ToolAfterCallContext]) -> ToolAfterCallContext:
    before, after = events
    assert isinstance(before, ToolBeforeCallContext)
    assert isinstance(after, ToolAfterCallContext)
    assert before.arguments == after.arguments
    assert after.arguments["action"] == "start"
    assert after.duration_ms >= 0
    for ctx in (before, after):
        assert ctx.shown is False
        assert ctx.chat_preview() is None
    return after


def _attributed_request(*, structured: bool) -> tuple[ResponseRequest, str]:
    request = _plain_request(_target())
    speaker = "@relay:localhost"
    block = render_msg_tag(sender=speaker, body=request.prompt, event_id="$event", display_name="Relay")
    origin = replace(request.response_envelope.origin, transport_sender_id=speaker, acts_for_requester=True)
    return replace(
        request,
        response_envelope=replace(request.response_envelope, origin=origin),
        prompt=block if structured else request.prompt,
        current_prompt_is_structured=structured,
        member_display_names={speaker: "Relay"},
    ), block


@pytest.mark.parametrize(
    ("structured", "defer"),
    [(False, False), (True, False), (True, "code_mode")],
    ids=["plain", "structured", "code-mode"],
)
@pytest.mark.skipif(
    not background_script_supervision_supported(),
    reason="Local execution requires process supervision",
)
async def test_saved_workflow_creates_one_reply_and_an_independent_graph_card(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    local_stack: LocalWorkflowStack,  # noqa: F811 - pytest fixture
    structured: bool,
    defer: ToolDeferMode,
) -> None:
    """The planner starts a saved workflow even when its toolkit is hidden from ordinary model calls."""
    turn = await _turn(
        tmp_path / "bot",
        monkeypatch,
        streaming=True,
        scripts={"default": []},
        tools=(ToolConfigEntry(name="workflow", defer=defer),),
    )
    local_stack.script_store = ScriptRunStore(turn.bot.runtime_paths)
    local_stack.scripts.store = local_stack.broker.store = local_stack.script_store
    context = _wire(turn, local_stack)
    assert turn.bot.config.agents["general"].show_tool_calls is True
    events: list[ToolBeforeCallContext | ToolAfterCallContext] = []
    plans, ended = _planner(turn, *_tool_hooks(events))
    request, prompt_block = _attributed_request(structured=structured)
    views = RunViews(
        local_stack.engine,
        client=lambda _: turn.bot.client,
        homeserver_url="http://localhost",
        live_frames=lambda: False,
    )
    await views.start()
    try:
        await turn.runner.generate_response(request)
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
    assert record.messages[0].role == "user"
    after = _after_start(events)
    assert (after.result, after.error, after.blocked) == ("Saved answer", None, False)
    payload = _payload(turn)
    assert payload["status"] == "completed"
    assert payload["usage"].keys() == {"duration"}
    assert ended[-1].run is not None
    assert ended[-1].run.provider_calls == ()
    storage = turn.runner.deps.state_writer.create_storage(context.execution_identity)
    assert usage_rows(storage, record.run_id) == []
    scope = turn.runner.deps.state_writer.history_scope()
    session = storage.load_session(context.session_id)
    assert session is not None
    history = scope_history_messages(
        session.runs,
        scope=scope,
        num_history_runs=1,
        num_history_messages=None,
        max_tool_calls_from_history=None,
    )
    intro = turn.bot.config.get_prompt("CURRENT_MESSAGE_PROMPT_INTRO")
    assert [(m.role, m.content) for m in history] == [("user", intro + prompt_block), ("assistant", "Saved answer")]

    async def redacted(event_ids: tuple[str, ...]) -> dict[str, str | None]:
        assert "$event" in event_ids
        return {"$event": None}

    assert await remove_history_of_redacted_events(storage, session, redacted) == ["$event"]
    assert storage.get_run(record.run_id) is None


async def _assert_interruption(turn: _Turn, stack: WorkflowStack, status: RunStatus) -> RunRecord:
    (record,) = turn.agent_runs()
    scope = turn.runner.deps.state_writer.history_scope()
    assert isinstance(record, RunRecord)
    assert is_interrupted_replay_run(record)
    assert replays_in_scope(record, scope)
    assert record.metadata is not None
    assert record.metadata["mindroom_original_status"] == status.name
    assert record.metadata[MATRIX_RESPONSE_EVENT_ID_METADATA_KEY] == (await turn.reply()).event_id
    assert _plain_request(_target()).prompt in str(record.messages[0].content)
    storage = turn.runner.deps.state_writer.create_storage(stack.context.execution_identity, scope=scope)
    assert usage_rows(storage, record.run_id) == []
    return record


@pytest.mark.parametrize("refusal", ["approval", "veto", "jobs", "tool"])
async def test_start_boundary_never_runs_a_refused_workflow(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
    refusal: str,
) -> None:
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

    events: list[ToolBeforeCallContext | ToolAfterCallContext] = []
    reason = "Denied by policy." if refusal == "veto" else ""
    plans, ended = _planner(turn, *_tool_hooks(events, veto=reason))
    if refusal in ("jobs", "tool"):
        turn.models["default"].turns.append(answer("Normal reply"))
    request, prompt_block = _attributed_request(structured=refusal == "veto")
    await turn.runner.generate_response(request)
    assert stack.store.list_runs() == []
    if refusal in ("jobs", "tool"):
        assert plans[0].available_workflows == ()
        assert turn.homeserver.bodies[-1] == "Normal reply"
    else:
        assert ended[-1].outcome is TurnOutcome.FAILED
        record = await _assert_interruption(turn, stack, RunStatus.error)
        assert record.messages[0].content == config.get_prompt("CURRENT_MESSAGE_PROMPT_INTRO") + prompt_block
        assert turn.models["default"].requests == []
        assert _payload(turn)["status"] == "error"
        assert "model" not in _payload(turn)
    if refusal == "veto":
        assert config.agents["general"].show_tool_calls is True
        after = _after_start(events)
        assert after.blocked
        assert after.error is None
        assert isinstance(after.result, str)
        assert reason in after.result
    else:
        assert events == []


async def test_stop_pairs_start_hooks_when_environment_is_waiting(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
) -> None:
    """Stop during environment collection pairs the hidden call without reserving a workflow."""
    turn, stack = direct
    collecting = asyncio.Event()
    events: list[ToolBeforeCallContext | ToolAfterCallContext] = []

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def environment(_ctx: ToolEnvironmentContext) -> None:
        collecting.set()
        await asyncio.Future()

    _planner(turn, environment, *_tool_hooks(events))
    task = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    await asyncio.wait_for(collecting.wait(), SETTLE_TIMEOUT_SECONDS)
    assert await _stop(turn)
    await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
    assert isinstance(_after_start(events).error, asyncio.CancelledError)
    assert stack.store.list_runs() == []


async def test_selection_placeholder_only_advertises_model_without_planners(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
) -> None:
    """An acknowledgement cannot predict the planner's choice to run without a lead model."""
    turn, _ = direct
    target = _target()
    assert turn.runner.placeholder_ai_run_content(target, requester_id="@user:localhost")
    _planner(turn)
    assert turn.runner.placeholder_ai_run_content(target, requester_id="@user:localhost") == {}


async def test_a_workflow_planner_cannot_replace_the_goal_turn(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
) -> None:
    """A saved workflow cannot replace a goal turn or its native completion tool."""
    turn, stack = direct
    plans, _ = _planner(turn)
    model = turn.models["default"]
    model.turns.extend([calls(tool_call("complete_goal", "finish")), answer("Goal done.")])
    request = replace(_plain_request(_target()), prompt="/goal Check the report", disposition=SourceDisposition.GOAL)

    await turn.runner.generate_response(request)

    assert [plan.available_workflows for plan in plans] == [()]
    assert stack.store.list_runs() == []
    assert "complete_goal" in {tool.name for tool in model.requests[0].tools}
    [run] = turn.agent_runs()
    assert restore_owner_run(run) == OwnerRun(OwnerRunOption.GOAL, request.sources.delivery_id, fulfilled=True)
    assert any("Goal done." in body for body in turn.homeserver.bodies)


async def test_waiting_question_stays_inside_the_cancellable_reply(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
) -> None:
    """A workflow question can be answered without first releasing the agent's reply lock."""
    turn, stack = direct
    _, ended = _planner(turn)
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
    await stack.finish_attempt((await stack.settled(receipt)).result)
    await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
    assert [ctx.event_name for ctx in ended] == [EVENT_TURN_ENDED]
    assert "Yes" in turn.homeserver.bodies


async def test_workflow_failure_ignores_an_empty_output_header(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
) -> None:
    """An exit with no script output still tells the requester what failed."""
    turn, stack = direct
    _, ended = _planner(turn)
    task = await _start(turn, stack)
    await stack.finish_attempt(error="Command exited with status 1.\nOutput:\n")
    await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
    assert turn.homeserver.bodies[-1] == "Workflow failed: Command exited with status 1."
    assert ended[-1].outcome is TurnOutcome.FAILED


@pytest.mark.parametrize("stop", ["cost-cap", "user"])
async def test_workflow_partial_spend_survives_stop_or_cost_failure(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """The last waiter reconciles children on Stop; the cost cap is instead a failed reply with known child spend."""
    turn, stack = direct
    needs_stop = stop == "user"
    events: list[ToolBeforeCallContext | ToolAfterCallContext] = []
    _, ended = _planner(turn, *_tool_hooks(events), cap=None if needs_stop else 0.00001)
    turn.bot.config.models["default"].pricing = ModelPricing(input=1, output=2)
    child = stack.child_script(answer("Child.", usage(11, 3)), [Await(asyncio.Event().wait)], agent="general")
    stack.script_agents(monkeypatch, provider=pipeline_provider)
    task = await _start(turn, stack)
    receipt = await stack.submit("@0", "agent", {"prompt": "Work."})
    done = await stack.settled(receipt)
    assert done.result == "Child.", done
    if needs_stop:
        await stack.until(lambda: stack.store.usage_summary(stack.run_id).totals["input_tokens"] == 11)
        await stack.submit("@1", "agent", {"prompt": "Wait."})
        await stack.until(lambda: len(child.requests) == 2)
        assert await _stop(turn)
    else:
        assert (await stack.submit("@1", "agent", {"prompt": "More work."})).state == "queued"
    await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
    assert ended[-1].outcome is (TurnOutcome.CANCELLED if needs_stop else TurnOutcome.FAILED)
    summary = ended[-1].run
    assert summary is not None
    assert summary.subagents_cost_usd == Decimal("0.000017")
    assert len(summary.provider_calls) == (2 if needs_stop else 1)
    payload = _payload(turn)
    assert payload["status"] == ("cancelled" if needs_stop else "error")
    assert payload["usage"]["input_tokens"] == 11
    assert "model" not in payload
    after = _after_start(events)
    assert after.result is None
    assert not after.blocked
    assert isinstance(after.error, asyncio.CancelledError if needs_stop else WorkflowRunStoreError)
    assert stack.store.get_run(stack.run_id).state is not WorkflowRunState.RUNNING
    record = await _assert_interruption(turn, stack, RunStatus.cancelled if needs_stop else RunStatus.error)
    assert record.metadata is not None
    assert record.metadata["workflow_run_id"] == stack.run_id
    if needs_stop:
        assert stack.store.get_run(stack.run_id).state is WorkflowRunState.CANCELLED
        assert stack.node_job("@1").status == "cancelled"
    else:
        assert "Stopped at the cost limit" in str(record.content)


def _draft_request(request: ResponseRequest) -> ResponseRequest:
    envelope = request.response_envelope
    origin = replace(envelope.origin, restrictions=TurnRestrictions(no_tools=True))
    return replace(request, response_envelope=replace(envelope, origin=origin))


async def test_draft_only_reply_cannot_select_a_saved_workflow(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
) -> None:
    """Do not expose or start workflows, and persist the draft's policy with its model reply."""
    turn, stack = direct
    plans, _ = _planner(turn)
    model = turn.models["default"]
    model.turns.append(answer("Draft reply."))

    await turn.runner.generate_response(_draft_request(_plain_request(_target())))

    [plan] = plans
    assert plan.available_workflows == plan.available_tools == ()
    assert not stack.store.list_runs()
    assert model.requests[0].tool_choice == "none"
    [run] = turn.agent_runs()
    policy = TurnRestrictions(no_tools=True)
    assert run.metadata is not None
    assert run.metadata[TURN_RESTRICTIONS_KEY] == policy.to_dict()
    with pytest.raises(WorkflowRunStoreError, match=NO_TOOLS_DENIAL_MESSAGE):
        await authorize_direct_start(stack.context.with_turn_restrictions(policy), {})


@pytest.mark.parametrize("no_tools", [False, True], ids=["normal", "draft-only"])
async def test_replay_joins_saved_run_before_plugins_and_never_reads_changed_file(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
    *,
    no_tools: bool,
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
    replay = _plain_request(_target())
    if no_tools:
        replay = _draft_request(replay)
        turn.models["default"].turns.append(answer("Draft replay."))
    await turn.runner.generate_response(replay)
    assert len(plans) == (2 if no_tools else 1)
    assert len(stack.scripts.launched) == 1
    assert (await turn.reply()).state is ReplyState.COMPLETED
    if no_tools:
        assert plans[-1].available_workflows == ()
        [request] = turn.models["default"].requests
        assert request.tool_choice == "none"
        assert "Draft replay." in turn.homeserver.bodies
        assert "Saved answer" not in turn.homeserver.bodies
    else:
        assert turn.homeserver.bodies.count("Saved answer") == 1
        assert len(turn.agent_runs()) == 1


async def test_rerun_of_workflow_reply_uses_only_the_requested_model(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An authorized reaction rerun runs one model, not the completed workflow a second time."""
    turn, stack = direct
    turn.bot.config.models["other"] = ModelConfig(provider="openai", id="another-model")
    other = turn.models["other"] = ScriptedModel([answer("Model reply.")])
    install_model_providers(monkeypatch, turn.models)

    @hook(EVENT_REACTION_RECEIVED)
    async def react(ctx: ReactionReceivedContext) -> None:
        assert (await ctx.request_rerun(model_name="other")).accepted

    plans, _ = _planner(turn, react)
    original = asyncio.create_task(_original(turn))
    await stack.until(lambda: any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs()))
    stack.run_id = stack.store.list_runs()[0].run_id
    await stack.finish_attempt("Saved answer")
    await _emit(turn.bot, await original)
    await stack.until(lambda: "Model reply." in turn.homeserver.bodies)
    assert len(plans) == len(stack.scripts.launched) == len(other.requests) == 1
    assert turn.models["default"].requests == []


async def test_observation_failures_do_not_mask_stop(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure reading the terminal snapshot or dispatching the after observer cannot turn Stop into a reply."""
    turn, stack = direct
    _, ended = _planner(turn)
    observed = []
    dispatch = dispatch_external_tool_hooks

    async def failed_after(*, before: bool, **kwargs: Any) -> str | None:  # noqa: ANN401 - dispatcher arguments
        if before:
            return await dispatch(before=True, **kwargs)
        observed.append(kwargs["error"])
        msg = "After-call dispatch unavailable"
        raise RuntimeError(msg)

    def failed_summary(*_args: object) -> None:
        msg = "Usage storage unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(workflow_start, "dispatch_external_tool_hooks", failed_after)
    monkeypatch.setattr("mindroom.reply_turn.workflow.workflow_reply_summary", failed_summary)
    task = await _start(turn, stack)
    assert await _stop(turn)
    await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
    assert ended[-1].outcome is TurnOutcome.CANCELLED
    (error,) = observed
    assert isinstance(error, asyncio.CancelledError)


@pytest.mark.parametrize("match", [{"source": "*"}, {"name": "brief"}], ids=["inline-only", "named"])
async def test_approval_matches_the_exact_saved_workflow_call(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
    match: dict[str, str],
) -> None:
    """A saved start has no inline source argument; a rule naming that saved workflow still refuses it."""
    turn, stack = direct
    save_source(stack.context.agent_workspace_root(), "brief", _SOURCE)
    rule = ApprovalRuleConfig(match="workflow_write", arguments={"action": "start", **match}, action="require_approval")
    turn.bot.config.tool_approval = ToolApprovalConfig(rules=[rule])
    _, ended = _planner(turn, name="brief")
    if "source" in match:
        task = await _start(turn, stack)
        await stack.finish_attempt("Brief ready.")
        await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
        assert ended[-1].outcome is TurnOutcome.COMPLETED
    else:
        await turn.runner.generate_response(_plain_request(_target()))
        assert ended[-1].outcome is TurnOutcome.FAILED
        assert stack.store.list_runs() == []
        assert "requires tool approval" in turn.homeserver.bodies[-1]


async def test_bot_replacement_replays_the_running_workflow_without_relaunching_it(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
) -> None:
    """A bot replacement hands off the reply without stopping the orchestrator or the script."""
    turn, stack = direct
    plans, _ = _planner(turn)
    task = await _start(turn, stack)
    run = stack.store.get_run(stack.run_id)
    assert turn.bot.orchestrator.running

    request_task_cancel(task, process_shutdown=True)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert turn.bot.orchestrator.running
    assert stack.store.get_run(run.run_id).state is WorkflowRunState.RUNNING
    assert await turn.pending()

    turn.bot._reply_runtime.generation += "-replacement"
    await turn.bot._reply_runtime.start()
    replay = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    await stack.until(lambda: stack.engine.attended(run.owner))
    await stack.finish_attempt("Saved answer")
    await asyncio.wait_for(replay, SETTLE_TIMEOUT_SECONDS)
    reply = await turn.reply()
    spans = await turn.bot.journal_principal().replies.spans(reply.reply_id)
    assert spans[-1].kind is SpanKind.REPLAY
    assert reply.state is ReplyState.COMPLETED
    assert len(plans) == len(stack.scripts.launched) == turn.homeserver.bodies.count("Saved answer") == 1


@pytest.mark.parametrize("stopped", [False, True], ids=["reply-still-open", "stop-recorded"])
async def test_shutdown_during_workflow_leaves_history_empty_until_replay(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
    stopped: bool,
) -> None:
    """A shutdown saves no interruption into scoped history and leaves the reply to its successor."""
    turn, stack = direct
    plans, _ = _planner(turn)
    task = await _start(turn, stack)
    run = stack.store.get_run(stack.run_id)
    turn.bot.orchestrator.running = False
    request_task_cancel(task, process_shutdown=True)
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        turn.bot.orchestrator.running = True
    assert turn.agent_runs() == []
    assert await turn.pending()
    reply = await turn.reply()
    principal = turn.bot.journal_principal()
    if stopped:
        stop = await principal.replies.stop(reply.reply_id, receipt_order=7, now_ns=time.time_ns())
        assert stop is not None
        assert stop.transition.reply.unapplied_stop

    await stack.restart()
    _wire(turn, stack)
    assert run.script_run_id is not None
    assert stack.script_store.get_run(run.script_run_id).cancellation_reason == RUNTIME_SHUTDOWN
    assert await stack.maintain(reply_open=turn.bot.orchestrator._workflow_runtime.reply_open) == []
    assert stack.scripts.launched == []
    assert stack.store.get_run(run.run_id).state is (
        WorkflowRunState.INTERRUPTED if stopped else WorkflowRunState.STARTING
    )
    if stopped:
        return

    turn.bot._reply_runtime.generation += "-replacement"
    await turn.bot._reply_runtime.start()
    replay = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    await stack.until(lambda: stack.store.get_run(run.run_id).attempt == 2 and bool(stack.scripts.launched))
    await stack.finish_attempt("Saved answer")
    await asyncio.wait_for(replay, SETTLE_TIMEOUT_SECONDS)
    assert len(plans) == len(stack.scripts.launched) == 1
    spans = await principal.replies.spans(reply.reply_id)
    assert spans[-1].kind is SpanKind.REPLAY
    assert turn.homeserver.bodies.count("Saved answer") == 1
    (answer_record,) = turn.agent_runs()
    assert not is_interrupted_replay_run(answer_record)
    assert answer_record.content == "Saved answer"


@pytest.mark.parametrize("stop", [False, True], ids=["fence-clears", "user-stop"])
async def test_replayed_workflow_reply_waits_for_script_launch_fence(
    direct: tuple[_Turn, WorkflowStack],  # noqa: F811 - pytest fixture
    monkeypatch: pytest.MonkeyPatch,
    *,
    stop: bool,
) -> None:
    """An open reply can retry its reserved first attempt, or cancel it while launches are fenced."""
    turn, stack = direct
    _planner(turn)
    monkeypatch.setattr(stack.engine, "launch", lambda *_args, **_options: asyncio.Event().wait())
    request = _plain_request(_target())
    task = asyncio.create_task(turn.runner.generate_response(request))
    await stack.until(stack.store.list_runs)
    (reserved,) = stack.store.list_runs()
    assert reserved.job_id is None
    assert (reserved.owner or "").startswith("turn:")
    assert (reserved.state, reserved.attempt, reserved.script_run_id) == (WorkflowRunState.STARTING, 0, None)
    request_task_cancel(task, process_shutdown=True)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await turn.pending()

    await stack.restart()
    _wire(turn, stack)
    stack.run_id = reserved.run_id
    assert await stack.maintain(reply_open=turn.bot.orchestrator._workflow_runtime.reply_open) == []
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.STARTING
    assert stack.scripts.launched == []
    stack.scripts.refuse_launch = ScriptRuntimeNotReadyError("Background script runtime reconciliation is in progress.")

    turn.bot._reply_runtime.generation += "-replacement"
    await turn.bot._reply_runtime.start()
    replay = asyncio.create_task(turn.runner.generate_response(request))
    await stack.until(lambda: stack.scripts.refused >= 2 or replay.done())
    waiting = stack.store.get_run(stack.run_id)
    assert (waiting.state, waiting.attempt) == (WorkflowRunState.STARTING, 0), turn.homeserver.bodies
    assert (waiting.script_run_id, waiting.idle_resumes) == (None, 0)
    assert stack.scripts.refused >= 2

    if stop:
        assert await _stop(turn)
    else:
        stack.scripts.refuse_launch = None
        await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)
        await stack.finish_attempt("Saved answer")
    await asyncio.wait_for(replay, SETTLE_TIMEOUT_SECONDS)
    run = stack.store.get_run(stack.run_id)
    if stop:
        assert (run.state, run.attempt, run.script_run_id) == (WorkflowRunState.CANCELLED, 0, None)
        assert (await turn.reply()).state is ReplyState.CANCELLED
        assert stack.scripts.launched == []
    else:
        assert (run.state, run.attempt, run.idle_resumes) == (WorkflowRunState.COMPLETED, 1, 0)
        assert (await turn.reply()).state is ReplyState.COMPLETED
        assert turn.homeserver.bodies.count("Saved answer") == 1
