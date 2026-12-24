"""The hooks an agent or team-leader run or resume installs on the agent loop, in the order the turn applies them.

An agent turn, an approval resume, a delegated child's resume, a team member's run or resume, and a team leader's
turn or resume install the hooks ``_loop_hooks`` composes once: the wait budget of managed tool-job calls, the
participation gate, the approval receipt, mid-turn compaction, the run's checkpoints, the output-limit answer,
portable tool search, the tool-call middleware, and the queued-message and tool-job notices. Which of those a run has
is an input: ``agent_loop_hooks`` and ``leader_loop_hooks`` name what an agent's and a leader's run differ by,
and ``HookTurn`` holds what every run takes from its turn. Every run has the approval receipt hook; the hook adds
the receipt only to the runs the bound approval continuation names (``mindroom.approval.receipt``). Every agent run
likewise has the hook that publishes a delegated child's usage, which does nothing in any other run
(``mindroom.delegation.lifecycle.child_usage_hook``).

The loop lets a hook's exception fail the run, so a mistake in a hook the run depends on surfaces. A hook whose
work a reply can do without catches and logs that work's failures itself: mid-turn compaction sends the request
uncompacted when its summary or storage fails, and the queued-message and job notices carry on without a judgment,
a Matrix reaction, or a job acknowledgement that failed.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom import ai_runtime
from mindroom.agent_loop.model_loop import ContinueText, LoopHooks, PassText, SendRequest, StopText, StreamSteerHook
from mindroom.agent_loop.output_limit import OutputLimitPolicy
from mindroom.agent_loop.tools import PlannedCall, decline_planned_call, failed_answer
from mindroom.ai_policy import refresh_active_ai_policy_scope, restricted_ai_policy_scope
from mindroom.approval.placement import freeze_worker_approval_options
from mindroom.approval.receipt import approval_receipt_hook
from mindroom.budgets.run_budget import current_run_cost_budget
from mindroom.config.models import ModelTable
from mindroom.custom_tools.read_tool_output import READ_TOOL_OUTPUT_NAME
from mindroom.delegation.lifecycle import (
    child_steering_before_request_hook,
    child_steering_continue_hook,
    child_usage_hook,
    running_child_run,
)
from mindroom.history.compaction_status import carry_live_compaction_request, settle_compaction_at_loop_end
from mindroom.history.context_gauge import ChildMeterLimits
from mindroom.history.message_content import has_in_turn_fallback, prune_in_turn_tool_images
from mindroom.history.mid_turn_compaction import mid_turn_compaction_hook
from mindroom.history.native_compaction_hook import native_compaction_after_turn_hook
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import configured_replay_plan
from mindroom.history.request_messages import replayed_history, request_layout
from mindroom.history.request_size import request_sizer
from mindroom.history.run_checkpoint import checkpoint_hooks
from mindroom.history.summary_message import is_scope_summary
from mindroom.history.tool_pruning import PRUNED_TOOL_OUTPUT_VERSION
from mindroom.history.types import HistoryScope
from mindroom.history.unread_tool_results import unread_tool_result_hooks
from mindroom.hooks.context import (
    AfterAnswerContext,
    BeforeRequestContext,
    RequestMessage,
    RequestToolCall,
    ToolBatchCall,
    ToolBeforeBatchContext,
)
from mindroom.hooks.enrichment import continuation_notice_message
from mindroom.hooks.execution import emit_after_answer, emit_before_request, emit_tool_before_batch
from mindroom.hooks.types import EVENT_TOOL_BEFORE_BATCH, EVENT_TURN_AFTER_ANSWER, EVENT_TURN_BEFORE_REQUEST
from mindroom.llm.message_meta import EMPTY_META
from mindroom.llm.messages import Message, is_media_follow_up, is_queued_notice_message, stored_tool_call
from mindroom.llm.provider import DeferredTools
from mindroom.llm.runs import RunRecord
from mindroom.llm.tool_search import resolve_call_tool_calls
from mindroom.memory.entrypoint_snapshots import stamp_entrypoint_snapshot
from mindroom.participation_hook import participation_hook
from mindroom.providers import registry as provider_registry
from mindroom.tool_jobs.consumption import acknowledge_saved_run
from mindroom.tool_jobs.execution import agent_tool_middleware, job_definitions_hook
from mindroom.tool_jobs.notices import clear_turn_start_job_notes, job_notice_hook
from mindroom.tool_system.runtime_context import live_runtime_config
from mindroom.tool_system.tool_hooks import resolve_loop_hooks, tool_hook_name
from mindroom.usage.storage import carry_request_usage
from mindroom.workflow_runs.peer_delivery import peer_mail_hooks

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.model_loop import (
        AfterTurnHook,
        AnswerToolCalls,
        BeforeRequestHook,
        ContinueAfterTextHook,
        LoopState,
        ModelCallBudget,
        OptionalInputHook,
        PlanToolBatchHook,
        RewriteRequestHook,
        TextContinuation,
        TurnLoopControl,
        TurnProgressHook,
    )
    from mindroom.agent_loop.spec import AgentSpec, RunContext
    from mindroom.agent_loop.tools import RefusedCall, ToolBatch
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.turn_recorder import TurnRecorder
    from mindroom.history.types import (
        CompactionLifecycle,
        HistoryPreparationInputs,
        ResolvedHistorySettings,
        ResolvedReplayPlan,
    )
    from mindroom.hooks.registry import HookRegistry
    from mindroom.llm.provider import ModelProvider, ModelRequest, ModelSelected, StopReason, TurnCompleted
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.participation import ParticipationGate
    from mindroom.run_storage import RunStorage
    from mindroom.teams.members import BuiltTeam
    from mindroom.tool_jobs.execution import JobActor
    from mindroom.tool_system.invocation import ToolMiddleware
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


@dataclass(frozen=True, slots=True, kw_only=True)
class HookTurn:
    """What one run or resume takes from its turn for its hooks, the same for an agent's and a leader's.

    ``storage`` is where the run stores, and ``replay_plan`` is the plan the run's requests replay the scope's stored
    history under, so a fold lands in the scope when they replay some; a run without a scope or a plan compacts within
    itself. ``model_name`` is the configured name of the model the run resolved, and ``prompt_id`` the turn's prompt;
    ``lifecycle`` and ``turn_recorder`` are the turn's compaction lifecycle and recorder, when the caller owns one.
    ``checkpoints`` can be off for voice calls and approval resumes that settle from the paused row. Goal resumes
    checkpoint completion before requesting more model output.
    ``memory_copy`` is the file of the MEMORY.md copy this turn's system prompt holds
    (``memory.entrypoint_snapshots``), None for a turn that sends none and for a resume, which may send a copy the
    file no longer holds.
    """

    config: Config
    runtime_paths: RuntimePaths
    model_name: str
    storage: RunStorage | None
    replay_plan: ResolvedReplayPlan | None
    prompt_id: str | None
    lifecycle: CompactionLifecycle | None = None
    turn_recorder: TurnRecorder | None = None
    checkpoints: bool = True
    memory_copy: Path | None = None
    history_inputs: HistoryPreparationInputs | None = None
    on_usage_updated: TurnProgressHook | None = None
    on_login_fallback: Callable[[ModelSelected], None] | None = None
    allow_tool_output_pruning: bool = True
    pruned_tool_output_version: int = PRUNED_TOOL_OUTPUT_VERSION
    execution_identity: ToolExecutionIdentity | None = None
    continue_after_text: tuple[ContinueAfterTextHook, ...] = ()
    model_call_budget: ModelCallBudget | None = None
    loop_control: TurnLoopControl | None = None


def offered_tool_output_version(spec: AgentSpec) -> int:
    """Use the lookup hint only when the run offers the built-in lookup."""
    lookup = spec.model_functions.get(READ_TOOL_OUTPUT_NAME)
    return (
        PRUNED_TOOL_OUTPUT_VERSION if lookup is not None and lookup.registered_toolkit == READ_TOOL_OUTPUT_NAME else 1
    )


def agent_loop_hooks(
    build: AgentBuild,
    turn: HookTurn,
    *,
    participation: ParticipationGate | None = None,
    queued_notices: bool = True,
    steering: bool = False,
) -> LoopHooks:
    """Return the hooks of one agent run or resume, from the build's model, history settings, tools, and jobs.

    The run compacts as its build's agent, and a top-level agent hears of its ended jobs. ``queued_notices`` is off
    for a team member, whose leader owns the turn's notices; ``steering`` is on for a run that owns its reply, which a
    requester Steer can end before a request commits or after a completed batch. A delegated child leaves that to its
    owner. A completed request that sent the conversation's MEMORY.md copy (``turn.memory_copy``) restarts the idle
    time before the conversation loads the file again.
    """
    jobs = build.tool_jobs
    agent_name = build.spec.id
    hooks = _loop_hooks(
        turn,
        model=build.spec.model,
        scope=HistoryScope(kind="agent", scope_id=agent_name),
        history_settings=build.history_settings,
        deferred_tools=build.request_template.deferred_tools,
        # PreparedAgentToolCatalog counts Bash and inner CLI calls, unlike record.counted_tool_calls.
        show_tool_limit=build.surface.mode != "minimal",
        tool_middleware=agent_tool_middleware(build),
        tool_hook_registry=build.tool_hook_registry,
        functions=build.spec.functions,
        participation=participation,
        job_definitions=jobs,
        # A delegated child cannot collect jobs; its caller hears when they end. A team member hears of its
        # own jobs too: the notice reaches only the member whose account posts an ad hoc team's replies.
        job_notices_for=jobs.name if jobs is not None and jobs.depth == 0 and not jobs.inline_only else None,
        queued_notices=queued_notices,
        steering=steering,
        before_compaction=(child_steering_before_request_hook(),),
        continue_after_text=(child_steering_continue_hook(),),
        mail_hooks=peer_mail_hooks(
            build,
            config=turn.config,
            runtime_paths=turn.runtime_paths,
            model_name=turn.model_name,
            history_inputs=turn.history_inputs,
            execution_identity=turn.execution_identity,
            storage=turn.storage,
        ),
    )
    # First, so a delegated child's usage shows before a compaction the request may wait for.
    hooks = replace(
        hooks,
        before_request=(child_usage_hook(turn.config), *hooks.before_request),
    )
    if (resolve := build.inline_tool_approval) is not None:
        plugin_plan = hooks.plan_tool_batch

        async def plan_inline(state: LoopState, batch: ToolBatch) -> ToolBatch:
            if plugin_plan is not None:
                batch = await plugin_plan(state, batch)
            return await resolve(agent_name, state, batch)

        hooks = replace(hooks, plan_tool_batch=plan_inline)
    memory_copy = turn.memory_copy
    if memory_copy is None:
        return hooks

    async def stamp_turn(_state: LoopState, request: ModelRequest, message: Message) -> None:
        if (
            request.overrides.prompt_cache
            and not message.meta.attempt_rewritten
            and message.meta.fallback_model is None
        ):
            await asyncio.to_thread(stamp_entrypoint_snapshot, memory_copy, now=time.time())

    return replace(hooks, after_turn=(*hooks.after_turn, stamp_turn))


def leader_loop_hooks(built: BuiltTeam, turn: HookTurn) -> LoopHooks:
    """Return the hooks of one team leader's turn or resume, from the built team's model, history settings, and jobs.

    The leader compacts in the team's scope. It has no participation gate, deferred tools, or job definitions.
    It owns the turn's queued-message notices and reply steering, and hears of its team's ended jobs.
    """
    jobs = built.leader_jobs
    # A rebuilt leader can resume without prepared history; its current surface bounds new marks too.
    version = min(turn.pruned_tool_output_version, offered_tool_output_version(built.spec.leader))
    if version != turn.pruned_tool_output_version:
        turn = replace(turn, pruned_tool_output_version=version)
    return _loop_hooks(
        turn,
        model=built.spec.leader.model,
        scope=HistoryScope(kind="team", scope_id=built.spec.leader.id),
        history_settings=built.history_settings,
        deferred_tools=DeferredTools(),
        tool_middleware=built.leader_middleware,
        tool_hook_registry=built.tool_hook_registry,
        functions=built.spec.leader.functions,
        # Hook filters name the configured team, not the channel-specific routing identity.
        batch_hook_agent_name=built.configured_team_name,
        participation=None,
        job_definitions=None,
        job_notices_for=jobs.name if jobs is not None else None,
        queued_notices=True,
        steering=True,
    )


def _pinned_models_with_live_policy(pinned: Config, live: Config) -> Config:
    """Apply live tags only to matching destinations, without changing pinned routes or fallbacks."""
    models = {
        name: model.model_copy(
            update={
                "tags": list(live_model.tags)
                if (live_model := live.models.get(name)) is not None
                and live_model.configured_destination() == model.configured_destination()
                else [],
            },
        )
        for name, model in pinned.models.items()
    }
    return pinned.model_copy(update={"ai_policy": live.ai_policy, "models": ModelTable(models)})


def _child_meter_limits(record: AnyRunRecord) -> ChildMeterLimits | None:
    observation = running_child_run()
    if observation is None or not observation.owns(record):
        return None
    child = observation.child
    workflow_node = child.workflow_run_id is not None
    work_time = None
    if workflow_node and (seconds := child.node_timeout_seconds) is not None:
        work_time = (observation.work_elapsed_seconds(now=time.monotonic()), seconds)
    budget = current_run_cost_budget()
    cap, partial = budget.child_cap_meter(child.delegation_id) if budget is not None else (None, False)
    return ChildMeterLimits(
        workflow_node=workflow_node,
        cap=cap,
        cap_partial=partial,
        work_time=work_time,
        scope_key=child.delegation_id,
    )


def _loop_hooks(  # noqa: C901 - composes independent optional hooks
    turn: HookTurn,
    *,
    model: ModelProvider,
    scope: HistoryScope,
    history_settings: ResolvedHistorySettings,
    deferred_tools: DeferredTools,
    show_tool_limit: bool = True,
    tool_middleware: tuple[ToolMiddleware, ...],
    participation: ParticipationGate | None,
    job_definitions: JobActor | None,
    job_notices_for: str | None,
    queued_notices: bool,
    steering: bool,
    tool_hook_registry: HookRegistry | None = None,
    functions: Mapping[str, ToolFunction] | None = None,
    batch_hook_agent_name: str | None = None,
    before_compaction: tuple[BeforeRequestHook, ...] = (),
    continue_after_text: tuple[ContinueAfterTextHook, ...] = (),
    mail_hooks: tuple[OptionalInputHook, AfterTurnHook, ContinueAfterTextHook] | None = None,
) -> LoopHooks:
    """Return the hooks of one run or resume, in the order the loop applies them before each request.

    The request cap is the loop's own and refuses a request before any hook runs; the wait budget of
    ``job_definitions``' managed calls joins their definitions first, so the participation decision and the
    compaction's sizing see the definitions the request sends; the participation gate decides next, so a reply that
    stays silent never compacts or requests; the bound approval receipt then joins the messages of a run that reads
    it, before its first request as a reader; in-turn tool-image pruning next batch-prunes older seen tool images
    unless the route enforces strict thinking prefixes or a fallback already answered in this turn. Parent steering
    joins before mid-turn compaction sizes the request. The checkpoint then saves the run's settled input and saves
    again before each tool batch runs. Queued-message notices follow every tool batch and a resume's entry when
    ``queued_notices`` is on. A ``steering`` run can end at such a
    batch or before a model request commits; the run hears of the ended jobs of
    ``job_notices_for`` after each batch.
    """
    before_request: list[BeforeRequestHook] = []
    if job_definitions is not None:
        before_request.append(job_definitions_hook(job_definitions))
    if participation is not None:

        async def judgment_model() -> ModelProvider:
            live = live_runtime_config() or turn.config
            with refresh_active_ai_policy_scope(live):
                if not live.ai_policy and restricted_ai_policy_scope() is None:
                    return model
                policy_config = (
                    turn.config if live is turn.config else _pinned_models_with_live_policy(turn.config, live)
                )
                return await provider_registry.abuild_model_provider(
                    policy_config,
                    turn.runtime_paths,
                    turn.model_name,
                    execution_identity=turn.execution_identity,
                    purpose="judgment",
                )

        before_request.append(participation_hook(participation, model, judgment_model=judgment_model))
    before_request.append(approval_receipt_hook)
    before_request.append(_prune_in_turn_tool_images_hook(model))
    before_request.extend(before_compaction)
    control = turn.loop_control
    if control is not None:
        before_request.append(control.before_compaction)
    # The peer hook owns the slot even when its inbox is empty; an omitted handoff must not stop a mail continuation.
    if mail_hooks is None:
        offer_results, optional_input, settle_optional_input = unread_tool_result_hooks()
    else:
        offer_results = None
        optional_input, settle_optional_input, continue_for_mail = mail_hooks
        continue_after_text = (*continue_after_text, continue_for_mail)
    before_request.append(
        mid_turn_compaction_hook(
            config=turn.config,
            runtime_paths=turn.runtime_paths,
            execution_identity=turn.execution_identity,
            scope=scope,
            model_name=turn.model_name,
            model=model,
            history_settings=history_settings,
            storage=turn.storage,
            replay_plan=turn.replay_plan,
            prompt_id=turn.prompt_id,
            lifecycle=turn.lifecycle,
            turn_recorder=turn.turn_recorder,
            inputs=turn.history_inputs,
            allow_tool_output_pruning=turn.allow_tool_output_pruning,
            pruned_tool_output_version=turn.pruned_tool_output_version,
            on_handoff_folded=clear_turn_start_job_notes,
            offer_unread_results=offer_results,
            show_tool_limit=show_tool_limit,
            child_limits=_child_meter_limits,
        ),
    )
    checkpoint = checkpoint_hooks(turn.storage, on_saved=acknowledge_saved_run) if turn.checkpoints else None
    if checkpoint is not None:
        before_request.append(checkpoint.before_request)
    storage = turn.storage
    notice_text = turn.config.get_prompt("QUEUED_MESSAGE_NOTICE_TEXT")
    check_queue = (
        partial(ai_runtime.queued_notice_on_text_continuation, notice_text=notice_text, steering=steering)
        if queued_notices
        else None
    )
    hook_agent = batch_hook_agent_name or scope.scope_id
    after_answer, skip_goal = _answer_plugins(turn, hook_agent, tool_hook_registry, check_queue)
    text_hooks = (*continue_after_text, *turn.continue_after_text)
    if check_queue is not None:
        text_hooks = tuple(map(check_queue, text_hooks))
    if turn.continue_after_text:
        boundary = len(continue_after_text)
        text_hooks = (*text_hooks[:boundary], skip_goal, *text_hooks[boundary:])
    text_hooks = (after_answer, *text_hooks)
    if control is not None:
        text_hooks = (control.continue_after_text, *text_hooks)
    output_limit = OutputLimitPolicy()

    def retry_empty_output(messages: Sequence[Message]) -> Message | None:
        """Do not retry a cut-off wrap-up while a newer message waits."""
        return None if ai_runtime.told_to_pause(messages) else output_limit.retry_empty_output(messages)

    def settle_loop_end(
        messages: list[Message],
        record: AnyRunRecord,
        run: RunContext,
        *,
        paused: bool,
        interrupted: bool,
        results_unsent: bool,
    ) -> None:
        if paused:
            freeze_worker_approval_options(
                record.requirements,
                turn.runtime_paths,
                batch_hook_agent_name or scope.scope_id,
                functions or {},
            )
        settle_compaction_at_loop_end(
            messages,
            record,
            run,
            paused=paused,
            interrupted=interrupted,
            results_unsent=results_unsent,
        )

    return LoopHooks(
        on_run_start=carry_live_compaction_request,
        before_request=tuple(before_request),
        rewrite_request=_request_rewriter(turn, model, scope, history_settings, hook_agent, tool_hook_registry),
        stream_steer=_stream_steer if queued_notices and steering else None,
        continue_after_text=text_hooks,
        model_call_budget=turn.model_call_budget,
        turn_control=control,
        optional_input=optional_input,
        after_turn=(
            settle_optional_input,
            native_compaction_after_turn_hook(
                config=turn.config,
                scope=scope,
                model_name=turn.model_name,
                model=model,
                session_runs=(lambda: storage.session.runs) if storage is not None else (),
            ),
        ),
        answer_tool_calls=_answer_tool_calls(output_limit.answer_tool_calls),
        retry_empty_output=retry_empty_output,
        rewrite_tool_calls=resolve_call_tool_calls if deferred_tools.portable else None,
        plan_tool_batch=_tool_batch_planner(turn, scope.scope_id, tool_hook_registry, agent_name=batch_hook_agent_name),
        before_dispatch=checkpoint.before_dispatch if checkpoint is not None else None,
        tool_middleware=tool_middleware,
        after_tool_batch=(
            *((ai_runtime.queued_notice_after_tool_batch(notice_text, steering=steering),) if queued_notices else ()),
            *((job_notice_hook(job_notices_for),) if job_notices_for is not None else ()),
        ),
        on_resume_entry=(
            (ai_runtime.queued_notice_on_resume_entry(notice_text, steering=steering),) if queued_notices else ()
        ),
        on_usage_updated=turn.on_usage_updated,
        on_login_fallback=turn.on_login_fallback,
        on_loop_end=settle_loop_end,
    )


def _request_view(message: Message) -> RequestMessage:
    return RequestMessage(
        role=message.role,
        id=message.id,
        text=message.authored_text(),
        tool_calls=tuple(
            RequestToolCall(id=call["id"], name=function["name"], arguments=function.get("arguments") or "{}")
            for call in message.tool_calls or ()
            if call.get("id") and (function := call.get("function")) and function.get("name")
        ),
        tool_call_id=message.tool_call_id,
        tool_name=message.tool_name,
        has_media=bool(message.images or message.audio or message.videos or message.files),
        is_context=message.is_turn_context or is_queued_notice_message(message) or is_media_follow_up(message),
    )


def _render_request_message(view: RequestMessage, originals: Mapping[str, tuple[Message, RequestMessage]]) -> Message:
    if (original := originals.get(view.id)) is not None:
        message, earlier = original
        if view == earlier:
            return message
        return replace(
            message,
            content=view.text,
            compressed_content=None,
            provider_data=None,
            reasoning_content=None,
            redacted_reasoning_content=None,
            meta=EMPTY_META,
        )
    return Message(
        id=view.id,
        role=view.role,
        content=view.text,
        tool_call_id=view.tool_call_id,
        tool_name=view.tool_name,
        tool_calls=[stored_tool_call(call.id, call.name, call.arguments) for call in view.tool_calls] or None,
    )


def _whole_request_history(
    turn: HookTurn,
    scope: HistoryScope,
    settings: ResolvedHistorySettings,
    messages: Sequence[Message],
) -> Sequence[Message]:
    plan, storage = turn.replay_plan, turn.storage
    if plan is None or plan.mode not in ("limited", "disabled") or not plan.add_history_to_context or storage is None:
        return messages
    history, summary = replayed_history(
        storage.session,
        scope,
        settings,
        configured_replay_plan(history_settings=settings, estimated_tokens=0),
    )
    current = {message.id: message for message in messages if message.from_history}
    existing_summary = next((message for message in messages if is_scope_summary(message)), None)
    layout = request_layout(
        summary=summary,
        history=[
            *(message for message in messages if message.role == "system"),
            *(current.get(message.id, message) for message in history),
            *(m for m in messages if m.role != "system" and not m.from_history and not is_scope_summary(m)),
        ],
    )
    return [existing_summary if existing_summary is not None and is_scope_summary(m) else m for m in layout]


def _plugin_context(
    turn: HookTurn,
    state: LoopState,
    agent: str | None,
    registry: HookRegistry | None,
    event: str,
    *,
    entity: str | None = None,
) -> tuple[HookRegistry, dict[str, Any]] | None:
    resolved = resolve_loop_hooks(
        event,
        turn.config,
        turn.runtime_paths,
        identity=turn.execution_identity,
        detached_registry=registry,
    )
    if resolved is None:
        return None
    kwargs = resolved.turn_hook_context_kwargs(event)
    if event != EVENT_TOOL_BEFORE_BATCH:
        kwargs.pop("shown")
    kwargs.update(
        agent_name=agent or resolved.agent_name or entity,
        requester_id=resolved.requester_id or state.run.user_id,
        session_id=resolved.session_id or state.run.session_id,
    )
    return resolved.hooks.registry, kwargs


def _request_rewriter(
    turn: HookTurn,
    model: ModelProvider,
    scope: HistoryScope,
    settings: ResolvedHistorySettings,
    agent: str,
    registry: HookRegistry | None,
) -> RewriteRequestHook:
    async def rewrite(state: LoopState, request: ModelRequest) -> ModelRequest:
        resolved = _plugin_context(turn, state, agent, registry, EVENT_TURN_BEFORE_REQUEST)
        if resolved is None:
            return request
        hooks, kwargs = resolved
        messages = _whole_request_history(turn, scope, settings, request.messages)
        views = tuple(map(_request_view, messages))
        originals = {message.id: (message, view) for message, view in zip(messages, views, strict=True)}
        inputs = turn.history_inputs or resolve_history_preparation_inputs(
            config=turn.config,
            history_settings=settings,
            active_model_name=turn.model_name,
        )

        def replaced(views: Sequence[RequestMessage]) -> ModelRequest:
            return replace(
                request,
                messages=tuple(_render_request_message(view, originals) for view in views),
                native_compaction=None,
                compact_on_demand=False,
                portable_replay=True,
                prompt_hold=None,
                prompt_hold_pin=None,
            )

        async def count_tokens(views: Sequence[RequestMessage]) -> int:
            sizer = request_sizer(model, turn.config, turn.model_name)
            return (await asyncio.to_thread(sizer.size, replaced(views))).tokens

        result = await emit_before_request(
            hooks,
            BeforeRequestContext(
                **kwargs,
                messages=views,
                model_name=turn.model_name,
                token_limit=inputs.execution_plan.fit_limit_tokens,
                _count_tokens=count_tokens,
            ),
        )
        return request if result is None else replaced(result)

    return rewrite


_PLUGIN_CONTINUATIONS = "mindroom.turn.plugin_continuations"


def _answer_plugins(
    turn: HookTurn,
    agent: str,
    registry: HookRegistry | None,
    check_queue: Callable[[ContinueAfterTextHook], ContinueAfterTextHook] | None,
) -> tuple[ContinueAfterTextHook, ContinueAfterTextHook]:
    stopped_at: TurnCompleted | None = None

    async def decide(state: LoopState, answer: TurnCompleted) -> TextContinuation:
        if (
            answer.stop_reason not in (None, "end")
            or not state.can_request
            or (isinstance(state.record, RunRecord) and state.record.child_budget_stop)
            or not (text := answer.message.authored_text()).strip()
        ):
            return PassText()
        resolved = _plugin_context(turn, state, agent, registry, EVENT_TURN_AFTER_ANSWER)
        if resolved is None:
            return PassText()
        hooks, kwargs = resolved
        count = (state.record.metadata or {}).get(_PLUGIN_CONTINUATIONS, 0)
        continuations = count if isinstance(count, int) else 0
        choice = await emit_after_answer(
            hooks,
            AfterAnswerContext(
                **kwargs,
                messages=tuple(map(_request_view, state.messages)),
                answer=text,
                continuations=continuations,
            ),
        )
        if choice is None:
            return PassText()
        if choice is False:
            stopped = StopText()
        else:
            notice = continuation_notice_message(choice)

            async def propose(_state: LoopState, _answer: TurnCompleted) -> TextContinuation:
                return ContinueText(notice)

            stopped = ContinueText(notice) if check_queue is None else await check_queue(propose)(state, answer)
            if isinstance(stopped, ContinueText) and stopped.notice is notice:
                state.record.metadata = {**(state.record.metadata or {}), _PLUGIN_CONTINUATIONS: continuations + 1}
        if isinstance(stopped, StopText):
            nonlocal stopped_at
            stopped_at = answer
            return PassText()
        return stopped

    async def skip_goal(_state: LoopState, answer: TurnCompleted) -> TextContinuation:
        return StopText() if stopped_at is answer else PassText()

    return decide, skip_goal


def _tool_batch_planner(
    turn: HookTurn,
    entity: str,
    registry: HookRegistry | None,
    *,
    agent_name: str | None,
) -> PlanToolBatchHook:
    async def plan(state: LoopState, batch: ToolBatch) -> ToolBatch:
        resolved = _plugin_context(turn, state, agent_name, registry, EVENT_TOOL_BEFORE_BATCH, entity=entity)
        if resolved is None:
            return batch
        hooks, kwargs = resolved
        calls = tuple(
            ToolBatchCall(
                tool_call_id=call.execution.tool_call_id,
                tool_name=tool_hook_name(call.function),
                index=call.index,
                arguments=call.execution.tool_args or {},
                paused=call.execution.is_paused,
            )
            for call in batch.planned
        )
        await emit_tool_before_batch(hooks, ToolBeforeBatchContext(**kwargs, calls=calls))
        decisions = iter(calls)
        updated: list[PlannedCall | RefusedCall] = []
        for call in batch.calls:
            if isinstance(call, PlannedCall):
                decision = next(decisions)
                if decision.declined:
                    updated.append(decline_planned_call(call, decision.decline_reason))
                    continue
                call.stage = decision.stage
            updated.append(call)
        return replace(batch, calls=tuple(updated))

    return plan


def _stream_steer() -> StreamSteerHook | None:
    wait = ai_runtime.requester_steer_waiter()
    return None if wait is None else StreamSteerHook(wait, ai_runtime.accept_pre_output_steer, carry_request_usage)


def _prune_in_turn_tool_images_hook(model: ModelProvider) -> BeforeRequestHook:
    """Return a pre-request hook that batch-prunes older seen in-turn tool images.

    Skips pruning when the primary route enforces strict thinking prefixes or a fallback model already answered in
    this turn, because ``model.capabilities`` reflects the primary route and a strict fallback's signed thinking
    blocks cannot tolerate earlier prefix rewrites.
    """

    async def prune(state: LoopState) -> SendRequest:
        strict_thinking_prefix = model.capabilities.strict_thinking_prefix
        if (strict_thinking_prefix is not None and strict_thinking_prefix(state.request())) or has_in_turn_fallback(
            state.messages,
        ):
            return SendRequest()
        prune_in_turn_tool_images(state.messages)
        return SendRequest()

    return prune


_PAUSED_TOOL_CALL_RESULT = "Not run: a newer message arrived while you worked, so this turn ended before this call ran."


def _answer_tool_calls(output_limit: AnswerToolCalls) -> AnswerToolCalls:
    """Answer a cut-off response's calls, and end a run at calls it made after reading the pause notice, unrun.

    The pause notice asks for no new tool calls, and the newer message releases every wait at once, so a model that
    kept calling made each gated call a job waiting on a card of its own, without end.
    """

    def answer(messages: Sequence[Message], stop_reason: StopReason | None) -> list[Message] | None:
        if not ai_runtime.told_to_pause(messages[:-1]):
            return output_limit(messages, stop_reason)
        return [
            failed_answer(
                call.get("id"),
                (call.get("function") or {}).get("name"),
                _PAUSED_TOOL_CALL_RESULT,
                stop_after_tool_call=True,
            )
            for call in messages[-1].tool_calls or []
        ]

    return answer


__all__ = ["HookTurn", "agent_loop_hooks", "leader_loop_hooks", "offered_tool_output_version"]
