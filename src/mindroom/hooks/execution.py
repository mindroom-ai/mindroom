"""Hook execution helpers with timeouts and failure isolation."""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from contextvars import Context, ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from itertools import count
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from mindroom.background_tasks import create_background_task
from mindroom.budgets.limits import validate_max_cost_usd
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.entity_resolution import owner_matrix_id
from mindroom.judgment.observation import bind_judgment_observer
from mindroom.logging_config import get_logger
from mindroom.matrix.guarded_rooms import detached_room_guard_context
from mindroom.script_runs.launch_contract import MAX_SCRIPT_TOOL_REQUEST_BYTES
from mindroom.timing import elapsed_ms_since
from mindroom.tool_system.tool_environment import ToolEnvironment

from .context import (
    AfterAnswerContext,
    AgentLifecycleContext,
    ApprovalDecidedContext,
    ApprovalRequestedContext,
    BeforeRequestContext,
    BeforeResponseContext,
    CallHookContext,
    CompactionHookContext,
    ContactBeforeSendContext,
    CustomEventContext,
    FinalResponseDraft,
    FinalResponseTransformContext,
    HookContext,
    JudgmentCompletedContext,
    MessageEnrichContext,
    MessageReceivedContext,
    ReactionReceivedContext,
    RequestMessage,
    ResponseDraft,
    RoomMemberJoinedContext,
    RoomMemberLeftContext,
    ScheduleFiredContext,
    SessionHookContext,
    SystemEnrichContext,
    ToolAfterCallContext,
    ToolBeforeBatchContext,
    ToolBeforeCallContext,
    ToolEnvironmentContext,
    ToolResultTransformContext,
    TurnLifecycleContext,
    message_envelope_for_hook_context,
)
from .registry import HookRegistryLifetime
from .types import (
    EVENT_AGENT_STARTED,
    EVENT_BOT_READY,
    EVENT_JUDGMENT_COMPLETED,
    EVENT_MESSAGE_RECEIVED,
    EVENT_TOOL_BEFORE_BATCH,
    EVENT_TOOL_ENVIRONMENT,
    EVENT_TOOL_RESULT_TRANSFORM,
    EVENT_TURN_AFTER_ANSWER,
    EVENT_TURN_BEFORE_REQUEST,
    EVENT_TURN_RESOLVE_PLAN,
    EnrichmentItem,
    RegisteredHook,
    TurnPlan,
    WorkflowPlan,
    default_timeout_ms_for_event,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from contextlib import AbstractContextManager

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.judgment.observation import JudgmentSummary
    from mindroom.runtime_protocols import OrchestratorRuntime

    from .context import HookBindings, HookContextSupport, ToolBatchCall, TurnPlanContext
    from .registry import HookRegistry

__all__ = [
    "bot_judgment_observation",
    "emit",
    "emit_after_answer",
    "emit_before_request",
    "emit_collect",
    "emit_collect_environment",
    "emit_final_response_transform",
    "emit_gate",
    "emit_policy",
    "emit_tool_before_batch",
    "emit_tool_result_transform",
    "emit_transform",
    "emit_turn_plan",
    "has_service_bot_ready_hooks",
    "judgment_observation",
    "service_bot_ready_emission",
]

logger = get_logger(__name__)

_COLLECT_CONCURRENCY_LIMIT = 10
_MAX_EMIT_DEPTH = 3
_MAX_ROUTING_METADATA_BYTES = 4096
_MAX_PENDING_JUDGMENTS = 32
_pending_judgments: set[asyncio.Task[None]] = set()
_dropped_judgments = count(1)
_EMIT_DEPTH: ContextVar[int] = ContextVar("mindroom_hook_emit_depth", default=0)

type _TransformContext = BeforeResponseContext | FinalResponseTransformContext
type _TransformDraft = ResponseDraft | FinalResponseDraft


@dataclass(frozen=True, slots=True)
class _HookInvocationResult:
    succeeded: bool
    value: object | None = None


_ApprovalContext = ApprovalRequestedContext | ApprovalDecidedContext


def _scope_agent_name(context: HookContext) -> str | None:
    if isinstance(
        context,
        CallHookContext
        | JudgmentCompletedContext
        | ReactionReceivedContext
        | _ApprovalContext
        | CompactionHookContext
        | SessionHookContext
        | RoomMemberJoinedContext
        | RoomMemberLeftContext,
    ):
        return context.agent_name
    envelope = message_envelope_for_hook_context(context)
    if envelope is not None:
        return envelope.agent_name
    if isinstance(context, AgentLifecycleContext):
        return context.entity_name
    return None


def _scope_room_ids(context: HookContext) -> tuple[str, ...]:
    if isinstance(context, CallHookContext | JudgmentCompletedContext | _ApprovalContext):
        return (context.room_id,) if context.room_id else ()
    envelope = message_envelope_for_hook_context(context)
    if envelope is not None:
        return (envelope.room_id,)
    if isinstance(
        context,
        ScheduleFiredContext
        | ReactionReceivedContext
        | RoomMemberJoinedContext
        | RoomMemberLeftContext
        | CompactionHookContext
        | SessionHookContext,
    ):
        return (context.room_id,)
    if isinstance(context, AgentLifecycleContext):
        return context.rooms
    if isinstance(context, CustomEventContext) and context.room_id:
        return (context.room_id,)
    return ()


async def _emitter_runs_room_hooks(event_name: str, context: HookContext) -> bool:
    """Return whether this emission runs the event's room-scoped hooks, which one no runtime's bot made always does."""
    if isinstance(context, MessageReceivedContext) and context._routed:
        # The person's message holds the one claim, taken by the first bot it reached; its route takes none.
        return False
    lifetime = context._hook_registry_state
    if not isinstance(lifetime, HookRegistryLifetime):
        return True
    event_id = None
    if isinstance(context, MessageReceivedContext):
        event_id = context.envelope.source_event_id
    elif isinstance(context, ReactionReceivedContext | RoomMemberJoinedContext | RoomMemberLeftContext):
        event_id = context.event_id
    return await lifetime.runs_room_hooks(_scope_room_ids(context), event_name, event_id)


def _hook_in_scope(hook: RegisteredHook, context: HookContext, *, service: bool) -> bool:
    # The runtime's own bot:ready runs the service-scoped hooks and no others, and a bot's own runs the others.
    if (hook.scope == "service" and hook.event_name == EVENT_BOT_READY) != service:
        return False

    if (
        isinstance(context, JudgmentCompletedContext)
        and hook.scope is not None
        and not ((hook.scope == "agent" and context.agent_name) or (hook.scope == "room" and context.room_id))
    ):
        return False

    if hook.agents is not None:
        agent_name = _scope_agent_name(context)
        if agent_name is None or agent_name not in hook.agents:
            return False

    if hook.rooms is not None:
        room_ids = _scope_room_ids(context)
        if not any(room_id in hook.rooms for room_id in room_ids):
            return False

    return True


def _context_logger(hook: RegisteredHook) -> object:
    return get_logger("mindroom.hooks").bind(
        plugin_name=hook.plugin_name,
        hook_name=hook.hook_name,
        event_name=hook.event_name,
    )


def _snapshot_tool_observer_value(value: object | None) -> object | None:
    """Return an observer-safe snapshot that cannot mutate caller-visible state."""
    if value is None:
        return None
    try:
        return deepcopy(value)
    except Exception:
        return repr(value)


def _snapshot_tool_observer_error(error: BaseException | None) -> BaseException | None:
    """Return an isolated exception snapshot for after-call observer hooks."""
    if error is None:
        return None
    try:
        copied = deepcopy(error)
    except Exception:
        return Exception(str(error))
    return copied if isinstance(copied, BaseException) else Exception(str(error))


def _bind_hook_context(
    registry: HookRegistry,
    hook: RegisteredHook,
    context: HookContext,
) -> HookContext:
    """Return the copy of ``context`` one hook receives, under that hook's plugin name, settings, and logger."""
    # The additional replacement fields depend on the concrete context type.
    replacement_kwargs: dict[str, Any] = {
        "plugin_name": hook.plugin_name,
        "settings": deepcopy(hook.settings),
        "logger": _context_logger(hook),
        "_hook_registry_snapshot": registry,
    }
    if isinstance(
        context,
        ToolBeforeCallContext | ToolAfterCallContext | ToolResultTransformContext | ToolEnvironmentContext,
    ):
        replacement_kwargs["arguments"] = deepcopy(context.arguments)
    if isinstance(context, ToolBeforeBatchContext):
        replacement_kwargs["calls"] = deepcopy(context.calls)
    if isinstance(context, ToolAfterCallContext):
        replacement_kwargs["result"] = _snapshot_tool_observer_value(context.result)
        replacement_kwargs["error"] = _snapshot_tool_observer_error(context.error)
    if isinstance(context, MessageEnrichContext | SystemEnrichContext):
        replacement_kwargs["_items"] = []
    if isinstance(context, TurnLifecycleContext):
        replacement_kwargs["routing_metadata"] = deepcopy(context.routing_metadata)
    if isinstance(context, ScheduleFiredContext):
        replacement_kwargs["workflow"] = deepcopy(context.workflow)
    return replace(context, **replacement_kwargs)


def _merge_observer_context_changes(
    context: HookContext,
    hook_context: HookContext,
) -> None:
    """Propagate mutable observer fields back to the caller-visible context."""
    if isinstance(context, ToolBeforeCallContext) and isinstance(hook_context, ToolBeforeCallContext):
        context.declined = hook_context.declined
        context.decline_reason = hook_context.decline_reason
    if isinstance(context, MessageReceivedContext) and isinstance(hook_context, MessageReceivedContext):
        context.suppress = hook_context.suppress
    if isinstance(context, ScheduleFiredContext) and isinstance(hook_context, ScheduleFiredContext):
        context.message_text = hook_context.message_text
        context.suppress = hook_context.suppress


def _effective_timeout_ms(hook: RegisteredHook) -> int:
    return hook.timeout_ms if hook.timeout_ms is not None else default_timeout_ms_for_event(hook.event_name)


async def _invoke_hook(hook: RegisteredHook, context: HookContext) -> _HookInvocationResult:
    timeout_seconds = _effective_timeout_ms(hook) / 1000
    started_at = time.monotonic()
    try:
        async with asyncio.timeout(timeout_seconds) as deadline:
            result = await hook.callback(context)
        if deadline.expired():
            # The hook caught the cancellation its deadline sent and returned anyway, so it timed out.
            raise TimeoutError  # noqa: TRY301
    except asyncio.CancelledError:
        raise
    except (Exception, SystemExit) as error:
        duration_ms = elapsed_ms_since(started_at, ndigits=2)
        # These hooks can see arguments or conversation text.
        if hook.event_name in (EVENT_TOOL_BEFORE_BATCH, EVENT_TURN_BEFORE_REQUEST, EVENT_TURN_AFTER_ANSWER):
            log_failure = context.logger.bind(
                error_type=type(error).__name__,
                timed_out=isinstance(error, TimeoutError),
            ).error
        else:
            log_failure = context.logger.exception
        log_failure(
            "Hook execution failed",
            correlation_id=context.correlation_id,
            duration_ms=duration_ms,
            timeout_ms=_effective_timeout_ms(hook),
        )
        if hook.required and hook.event_name == EVENT_AGENT_STARTED:
            msg = f"Required startup hook {hook.plugin_name}:{hook.hook_name} failed"
            raise RuntimeError(msg) from error
        return _HookInvocationResult(succeeded=False)

    duration_ms = elapsed_ms_since(started_at, ndigits=2)
    context.logger.debug(
        "Hook execution succeeded",
        correlation_id=context.correlation_id,
        duration_ms=duration_ms,
    )
    return _HookInvocationResult(succeeded=True, value=result)


async def _invoke_stoppable_hook(hook: RegisteredHook, context: HookContext) -> _HookInvocationResult:
    task = asyncio.current_task()
    assert task is not None
    cancelling = task.cancelling()
    result = await _invoke_hook(hook, context)
    if task.cancelling() > cancelling:
        raise asyncio.CancelledError
    return result


async def _eligible_hooks(
    registry: HookRegistry,
    event_name: str,
    context: HookContext,
    *,
    service: bool = False,
) -> tuple[RegisteredHook, ...]:
    hooks = registry.hooks_for(event_name)
    if not hooks:
        return ()

    runs_room_hooks: bool | None = None
    eligible_hooks: list[RegisteredHook] = []
    for hook in hooks:
        if not _hook_in_scope(hook, context, service=service):
            continue
        if (
            isinstance(context, MessageReceivedContext)
            and event_name == EVENT_MESSAGE_RECEIVED
            and hook.plugin_name in context.skip_plugin_names
        ):
            continue
        # Asked last and once: the first emission with a room-scoped hook to run takes the event's claim.
        if hook.scope == "room":
            if runs_room_hooks is None:
                runs_room_hooks = await _emitter_runs_room_hooks(event_name, context)
            if not runs_room_hooks:
                continue
        eligible_hooks.append(hook)
    return tuple(eligible_hooks)


async def emit(
    registry: HookRegistry,
    event_name: str,
    context: HookContext,
    *,
    continue_on_cancelled: bool = False,
    service: bool = False,
    should_continue: Callable[[], bool] | None = None,
) -> None:
    """Run observer hooks serially for one event; ``service`` marks the runtime's own once-per-process ``bot:ready``."""
    depth = _EMIT_DEPTH.get()
    if depth >= _MAX_EMIT_DEPTH:
        logger.warning(
            "Dropping nested hook emission after recursion limit",
            event_name=event_name,
            correlation_id=context.correlation_id,
            max_depth=_MAX_EMIT_DEPTH,
        )
        return

    token = _EMIT_DEPTH.set(depth + 1)
    try:
        for hook in await _eligible_hooks(registry, event_name, context, service=service):
            if should_continue is not None and not should_continue():
                break
            hook_context = _bind_hook_context(registry, hook, context)
            try:
                await _invoke_hook(hook, hook_context)
            except asyncio.CancelledError:
                if not continue_on_cancelled:
                    raise
                hook_context.logger.warning(
                    "Hook execution cancelled during best-effort observer emission",
                    correlation_id=context.correlation_id,
                )
                continue
            _merge_observer_context_changes(context, hook_context)
    finally:
        _EMIT_DEPTH.reset(token)


def _json_snapshot(value: object, max_bytes: int) -> dict[str, Any]:
    if isinstance(value, dict):
        encoded = json.dumps(value, allow_nan=False, separators=(",", ":"))
        if len(encoded) <= max_bytes and (snapshot := json.loads(encoded)) == value:
            return snapshot
    msg = "Turn plan data must round-trip within its JSON size limit"
    raise ValueError(msg)


def _snapshot_workflow(plan: TurnPlan, context: TurnPlanContext) -> WorkflowPlan | None:
    if (workflow := plan.workflow) is None:
        return None
    if (
        plan.model_name is not None
        or plan.agent_mode is not None
        or not isinstance(workflow, WorkflowPlan)
        or not isinstance(workflow.name, str)
        or workflow.name not in context.available_workflows
    ):
        msg = "Invalid workflow proposal"
        raise ValueError(msg)
    args = _json_snapshot(workflow.args, MAX_SCRIPT_TOOL_REQUEST_BYTES)
    return replace(workflow, args=args, max_cost_usd=validate_max_cost_usd(workflow.max_cost_usd))


async def emit_turn_plan(registry: HookRegistry, context: TurnPlanContext) -> tuple[TurnPlan, str] | None:
    """Run the ordered planners until one returns a valid, whole proposal."""
    depth = _EMIT_DEPTH.get()
    if depth >= _MAX_EMIT_DEPTH:
        logger.warning("Dropping nested turn plan after recursion limit", correlation_id=context.correlation_id)
        return None
    token = _EMIT_DEPTH.set(depth + 1)
    try:
        for hook in await _eligible_hooks(registry, EVENT_TURN_RESOLVE_PLAN, context):
            hook_context = _bind_hook_context(registry, hook, context)
            proposal = (await _invoke_hook(hook, hook_context)).value
            if proposal is None:
                continue
            if (
                isinstance(proposal, TurnPlan)
                and (
                    proposal.model_name is None
                    or (isinstance(proposal.model_name, str) and proposal.model_name in context.config.models)
                )
                and proposal.agent_mode in (None, "standard", "minimal")
            ):
                try:
                    snapshot = _json_snapshot(proposal.routing_metadata, _MAX_ROUTING_METADATA_BYTES)
                    workflow = _snapshot_workflow(proposal, context)
                    return replace(proposal, routing_metadata=snapshot, workflow=workflow), hook.plugin_name
                except Exception:
                    hook_context.logger.debug("Turn plan snapshot failed", exc_info=True)
            hook_context.logger.warning("Ignoring invalid turn plan", correlation_id=context.correlation_id)
    finally:
        _EMIT_DEPTH.reset(token)
    return None


def judgment_observation(
    bindings: HookBindings | None,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    owner: object | None = None,
    correlation_id: str | None = None,
    agent_name: str | None = None,
    room_id: str | None = None,
    thread_id: str | None = None,
    turn_id: str | None = None,
    parent_turn_id: str | None = None,
) -> AbstractContextManager[None]:
    """Observe judgments in this scope without waiting for plugin hooks or sharing request authority."""
    event = EVENT_JUDGMENT_COMPLETED
    if bindings is None or not bindings.registry.has_hooks(event):
        return bind_judgment_observer(None)
    registry = bindings.registry
    base = bindings.context_kwargs(
        event,
        config=config,
        runtime_paths=runtime_paths,
        correlation_id=correlation_id or uuid4().hex,
    )

    def observe(summary: JudgmentSummary) -> None:
        if len(_pending_judgments) >= _MAX_PENDING_JUDGMENTS:
            dropped = next(_dropped_judgments)
            if dropped & (dropped - 1) == 0:
                logger.warning("Dropping judgment observations at capacity", dropped=dropped)
            return
        context = JudgmentCompletedContext(
            **base,
            summary=summary,
            agent_name=agent_name,
            room_id=room_id,
            thread_id=thread_id,
            turn_id=turn_id,
            parent_turn_id=parent_turn_id,
        )
        # Carry restrictions only. emit owns the depth increment and cap.
        detached = detached_room_guard_context()
        detached.run(_EMIT_DEPTH.set, _EMIT_DEPTH.get())
        task = create_background_task(
            emit(registry, event, context),
            name=event,
            owner=owner,
            context=detached,
        )
        _pending_judgments.add(task)
        task.add_done_callback(_pending_judgments.discard, context=Context())

    return bind_judgment_observer(observe)


def bot_judgment_observation(
    support: HookContextSupport,
    *,
    correlation_id: str,
    room_id: str,
    thread_id: str | None,
    turn_id: str | None = None,
) -> AbstractContextManager[None]:
    """Observe a bot's judgments before it has installed a tool runtime context."""
    if not support.registry.has_hooks(EVENT_JUDGMENT_COMPLETED):
        return bind_judgment_observer(None)
    return judgment_observation(
        support.bindings(),
        support.runtime.config,
        support.runtime_paths,
        owner=support.runtime,
        correlation_id=correlation_id,
        agent_name=support.agent_name,
        room_id=room_id,
        thread_id=thread_id,
        turn_id=turn_id,
    )


def has_service_bot_ready_hooks(registry: HookRegistry) -> bool:
    """Return whether startup has a service-scoped ready hook to notify."""
    return any(hook.scope == "service" for hook in registry.hooks_for(EVENT_BOT_READY))


def service_bot_ready_emission(orchestrator: OrchestratorRuntime) -> Callable[[], Awaitable[None]] | None:
    """Capture the runtime's one ``bot:ready`` for service-scoped hooks: the router entity, with the rooms bots joined.

    The hooks, config and joined rooms are this call's, so a replacement that begins before the result is called
    changes nothing the hooks see. None when no hook listens.
    """
    if not has_service_bot_ready_hooks(orchestrator.hook_registry_state.registry):
        return None
    bindings = orchestrator.service_hook_bindings()
    joined = (room_id for bot in orchestrator.agent_bots.values() if bot.client for room_id in bot.client.rooms)
    context = AgentLifecycleContext(
        **bindings.context_kwargs(
            EVENT_BOT_READY,
            config=orchestrator.config,
            runtime_paths=orchestrator.runtime_paths,
            correlation_id=f"{EVENT_BOT_READY}:service:{uuid4().hex}",
        ),
        entity_name=ROUTER_AGENT_NAME,
        entity_type="router",
        rooms=tuple(sorted(orchestrator.config.get_all_configured_rooms())),
        matrix_user_id=owner_matrix_id(orchestrator.runtime_paths),
        joined_room_ids=tuple(dict.fromkeys(joined)),
    )
    return partial(emit, bindings.registry, EVENT_BOT_READY, context, service=True)


async def emit_gate(
    registry: HookRegistry,
    event_name: str,
    context: ToolBeforeCallContext,
) -> None:
    """Run gate hooks serially and stop at an explicit decline or a required hook failure."""
    depth = _EMIT_DEPTH.get()
    if depth >= _MAX_EMIT_DEPTH:
        logger.warning(
            "Dropping nested hook emission after recursion limit",
            event_name=event_name,
            correlation_id=context.correlation_id,
            max_depth=_MAX_EMIT_DEPTH,
        )
        if any(hook.required for hook in await _eligible_hooks(registry, event_name, context)):
            context.decline("Required tool hook nested too deeply.")
        return

    token = _EMIT_DEPTH.set(depth + 1)
    try:
        for hook in await _eligible_hooks(registry, event_name, context):
            hook_context = cast(
                "ToolBeforeCallContext",
                _bind_hook_context(registry, hook, context),
            )
            invocation = await _invoke_stoppable_hook(hook, hook_context)
            if not invocation.succeeded:
                if hook.required:
                    context.decline("Required tool hook failed.")
                    return
                continue
            context.declined = hook_context.declined
            context.decline_reason = hook_context.decline_reason
            if context.declined:
                return
    finally:
        _EMIT_DEPTH.reset(token)


async def emit_policy(
    registry: HookRegistry,
    event_name: str,
    context: ContactBeforeSendContext,
) -> None:
    """Run policy hooks serially in priority order, failing closed.

    After each hook ``context`` takes its ``text``, ``verdict``, and ``feedback``, and the first verdict other than
    ``send`` stops the chain.
    A hook that fails or times out denies the send, as does a policy run nested too deeply.
    """
    depth = _EMIT_DEPTH.get()
    if depth >= _MAX_EMIT_DEPTH:
        logger.warning(
            "Denying contact policy emission after recursion limit",
            event_name=event_name,
            correlation_id=context.correlation_id,
            max_depth=_MAX_EMIT_DEPTH,
        )
        context.deny("Contact policy hooks nested too deeply.")
        return

    token = _EMIT_DEPTH.set(depth + 1)
    try:
        for hook in await _eligible_hooks(registry, event_name, context):
            hook_context = cast(
                "ContactBeforeSendContext",
                _bind_hook_context(registry, hook, context),
            )
            invocation = await _invoke_hook(hook, hook_context)
            if not invocation.succeeded:
                context.deny("A contact policy hook failed.")
                return
            context.text = hook_context.text
            context.verdict = hook_context.verdict
            context.feedback = hook_context.feedback
            if context.verdict != "send":
                return
    finally:
        _EMIT_DEPTH.reset(token)


def _valid_batch_decision(call: ToolBatchCall, updated: ToolBatchCall) -> bool:
    return (
        isinstance(updated.stage, int)
        and not isinstance(updated.stage, bool)
        and updated.stage >= call.stage
        and isinstance(updated.declined, bool)
        and isinstance(updated.decline_reason, str)
        and (updated.declined or not updated.decline_reason)
        and (not call.declined or (updated.declined and updated.decline_reason == call.decline_reason))
    )


async def emit_tool_before_batch(registry: HookRegistry, context: ToolBeforeBatchContext) -> bool:
    """Commit each eligible planner's decisions atomically, or decline the remaining calls and return False."""
    event_name = EVENT_TOOL_BEFORE_BATCH
    depth = _EMIT_DEPTH.get()
    if depth >= _MAX_EMIT_DEPTH:
        logger.warning(
            "Denying tool batch after recursion limit",
            event_name=event_name,
            correlation_id=context.correlation_id,
        )
    else:
        token = _EMIT_DEPTH.set(depth + 1)
        try:
            for hook in await _eligible_hooks(registry, event_name, context):
                hook_context = cast("ToolBeforeBatchContext", _bind_hook_context(registry, hook, context))
                snapshot = hook_context.calls
                invocation = await _invoke_stoppable_hook(hook, hook_context)
                if not invocation.succeeded:
                    break
                decisions = tuple(zip(context.calls, snapshot, strict=True))
                if hook_context.calls is not snapshot or not all(_valid_batch_decision(*pair) for pair in decisions):
                    hook_context.logger.error("Invalid tool batch plan", correlation_id=context.correlation_id)
                    break
                for call, updated in decisions:
                    if updated.declined:
                        call.decline(updated.decline_reason)
                    call.set_stage(updated.stage)
            else:
                return True
        finally:
            _EMIT_DEPTH.reset(token)
    for call in context.calls:
        call.decline("Tool batch planning failed")
    return False


async def emit_tool_result_transform(
    registry: HookRegistry,
    context: ToolResultTransformContext,
    *,
    rewritable: bool = True,
) -> tuple[str | None, bool]:
    """Return the checked text (or None if withheld) and whether a result-transform hook ran.

    Each hook returns a ``str`` to replace the text the hook before it left, or ``None`` to keep it. One that fails,
    times out, or returns anything else, or a run nested too deeply, stops the chain and withholds the result: None.
    A result that is not ``rewritable`` reaches every hook as itself; a replacement that contains it keeps it, and any
    other replacement withholds it. A Stop a hook caught still propagates.
    """
    hooks = await _eligible_hooks(registry, EVENT_TOOL_RESULT_TRANSFORM, context)
    if not hooks:
        return context.result, False
    log_kwargs = {"tool_name": context.tool_name, "agent_name": context.agent_name}
    depth = _EMIT_DEPTH.get()
    if depth >= _MAX_EMIT_DEPTH:
        logger.warning("Withheld tool result", **log_kwargs, reason="hooks nested too deeply")
        return None, False
    token = _EMIT_DEPTH.set(depth + 1)
    try:
        text = context.result
        for hook in hooks:
            hook_context = _bind_hook_context(registry, hook, replace(context, result=text))
            invocation = await _invoke_stoppable_hook(hook, hook_context)
            value = invocation.value
            # A hook that took a control result's text out wants it gone; it cannot be rewritten, so it is withheld.
            removed = not rewritable and isinstance(value, str) and text not in value
            if not invocation.succeeded or not isinstance(value, str | None) or removed:
                logger.warning(
                    "Withheld tool result",
                    **log_kwargs,
                    plugin_name=hook.plugin_name,
                    hook_name=hook.hook_name,
                )
                return None, True
            if value not in (None, text) and not rewritable:
                logger.info("Kept a control tool result a hook rewrote", **log_kwargs, hook_name=hook.hook_name)
            elif value is not None:
                text = value
        return text, True
    finally:
        _EMIT_DEPTH.reset(token)


def _tool_replay_issues(messages: Sequence[RequestMessage]) -> Counter[tuple[str, str | None]]:
    calls: Counter[str | None] = Counter()
    results: Counter[str | None] = Counter()
    ordered: Counter[str | None] = Counter()
    adjacent: Counter[str | None] = Counter()
    pending: Counter[str | None] = Counter()
    batch: Counter[str | None] = Counter()
    for message in messages:
        if message.role != "tool":
            batch = Counter(call.id for call in message.tool_calls)
            calls.update(batch)
            pending.update(batch)
            continue
        call_id = message.tool_call_id
        results[call_id] += 1
        if pending[call_id]:
            ordered[call_id] += 1
            pending[call_id] -= 1
        if batch[call_id]:
            adjacent[call_id] += 1
            batch[call_id] -= 1
        else:
            batch.clear()
    paired = calls & results
    return Counter(
        {
            (issue, call_id): count
            for issue, counts in (
                ("call", calls - results),
                ("result", results - calls),
                ("reversed", paired - ordered),
                ("separated", ordered - adjacent),
            )
            for call_id, count in counts.items()
        },
    )


def _request_rewrite(  # noqa: PLR0911 - reject each invalid shape without rendering it
    value: object,
    previous: tuple[RequestMessage, ...],
    originals: Mapping[str, RequestMessage],
) -> tuple[RequestMessage, ...] | None:
    if not isinstance(value, Sequence):
        return None
    try:
        messages = tuple(value)
        if not all(isinstance(m, RequestMessage) and isinstance(m.text, str) for m in messages):
            return None
        if messages == previous:
            return messages
        if not any(message.role != "system" for message in messages):
            return None
        for message in messages:
            original = originals.get(message.id)
            if original is not None:
                if replace(message, text=original.text) != original:
                    return None
            elif message.role not in ("system", "user", "assistant", "tool") or any(
                not isinstance(json.loads(call.arguments), dict) for call in message.tool_calls
            ):
                return None
        return None if _tool_replay_issues(messages) - _tool_replay_issues(previous) else messages
    except Exception:
        # Malformed views and custom sequence objects are hook failures too.
        return None


async def emit_before_request(
    registry: HookRegistry,
    context: BeforeRequestContext,
) -> tuple[RequestMessage, ...] | None:
    """Pass each valid rewrite to the next hook, or return None if none supplied one."""
    depth = _EMIT_DEPTH.get()
    if depth >= _MAX_EMIT_DEPTH:
        logger.warning(
            "Dropping nested hook emission after recursion limit",
            event_name=context.event_name,
            correlation_id=context.correlation_id,
            max_depth=_MAX_EMIT_DEPTH,
        )
        return None
    token = _EMIT_DEPTH.set(depth + 1)
    try:
        messages = None
        originals = {message.id: message for message in context.messages}
        for hook in await _eligible_hooks(registry, EVENT_TURN_BEFORE_REQUEST, context):
            previous = context.messages if messages is None else messages
            bound = _bind_hook_context(registry, hook, replace(context, messages=previous))
            invocation = await _invoke_stoppable_hook(hook, bound)
            if invocation.succeeded and invocation.value is not None:
                if (rewrite := _request_rewrite(invocation.value, previous, originals)) is not None:
                    messages = rewrite
                else:
                    bound.logger.error("Invalid model request rewrite", correlation_id=context.correlation_id)
        return messages
    finally:
        _EMIT_DEPTH.reset(token)


async def emit_after_answer(registry: HookRegistry, context: AfterAnswerContext) -> str | Literal[False] | None:
    """Return the first successful continuation or stop decision."""
    depth = _EMIT_DEPTH.get()
    if depth >= _MAX_EMIT_DEPTH:
        logger.warning(
            "Dropping nested hook emission after recursion limit",
            event_name=context.event_name,
            correlation_id=context.correlation_id,
            max_depth=_MAX_EMIT_DEPTH,
        )
        return None
    token = _EMIT_DEPTH.set(depth + 1)
    try:
        for hook in await _eligible_hooks(registry, EVENT_TURN_AFTER_ANSWER, context):
            bound = cast("AfterAnswerContext", _bind_hook_context(registry, hook, context))
            invocation = await _invoke_stoppable_hook(hook, bound)
            if not invocation.succeeded:
                continue
            if invocation.value is not None:
                bound.logger.error("Invalid after-answer return value", correlation_id=context.correlation_id)
            elif bound._decision is not None:
                return bound._decision
        return None
    finally:
        _EMIT_DEPTH.reset(token)


def _normalize_collector_result(
    result: object | None,
    hook_context: MessageEnrichContext | SystemEnrichContext,
) -> list[EnrichmentItem]:
    items = list(hook_context._items)
    if isinstance(result, EnrichmentItem):
        items.append(result)
        return items
    if isinstance(result, list) and all(isinstance(item, EnrichmentItem) for item in result):
        items.extend(cast("list[EnrichmentItem]", result))
    return items


async def _collect[C: HookContext](
    registry: HookRegistry,
    event_name: str,
    context: C,
) -> list[tuple[C, object | None]]:
    """Run collector hooks concurrently; return each finished hook's own context and return value, in hook order."""
    hooks = await _eligible_hooks(registry, event_name, context)
    if not hooks:
        return []

    semaphore = asyncio.Semaphore(_COLLECT_CONCURRENCY_LIMIT)

    async def run_hook(hook: RegisteredHook) -> tuple[C, object | None] | None:
        async with semaphore:
            hook_context = cast("C", _bind_hook_context(registry, hook, context))
            invocation = await _invoke_hook(hook, hook_context)
            return (hook_context, invocation.value) if invocation.succeeded else None

    results = await asyncio.gather(*(run_hook(hook) for hook in hooks))
    return [result for result in results if result is not None]


async def emit_collect(
    registry: HookRegistry,
    event_name: str,
    context: MessageEnrichContext | SystemEnrichContext,
) -> list[EnrichmentItem]:
    """Run collector hooks concurrently and return merged enrichment items."""
    return [
        item
        for hook_context, result in await _collect(registry, event_name, context)
        for item in _normalize_collector_result(result, hook_context)
    ]


async def emit_collect_environment(registry: HookRegistry, context: ToolEnvironmentContext) -> ToolEnvironment:
    """Run tool:environment hooks concurrently and return their changes, a later hook's over an earlier one's.

    The first hook in hook order that declines the call marks ``context`` declined with its reason.
    """
    environment = ToolEnvironment()
    for hook_context, _result in await _collect(registry, EVENT_TOOL_ENVIRONMENT, context):
        environment = environment.then(hook_context._environment)
        if hook_context.declined and not context.declined:
            context.decline(hook_context.decline_reason)
    return environment


async def emit_transform(
    registry: HookRegistry,
    event_name: str,
    context: BeforeResponseContext,
) -> ResponseDraft:
    """Run transformer hooks serially and return the final draft."""
    return cast(
        "ResponseDraft",
        await _emit_serial_transform(
            registry,
            event_name,
            context,
            copy_on_write=False,
            preserve_failed_draft=True,
            continue_on_cancelled=False,
        ),
    )


async def emit_final_response_transform(
    registry: HookRegistry,
    event_name: str,
    context: FinalResponseTransformContext,
) -> FinalResponseDraft:
    """Run final-response transform hooks serially with best-effort isolation."""
    return cast(
        "FinalResponseDraft",
        await _emit_serial_transform(
            registry,
            event_name,
            context,
            copy_on_write=True,
            preserve_failed_draft=False,
            continue_on_cancelled=True,
        ),
    )


def _next_transform_draft(
    current_draft: _TransformDraft,
    hook_context: _TransformContext,
    invocation: _HookInvocationResult,
    *,
    preserve_failed_draft: bool,
) -> _TransformDraft:
    if not invocation.succeeded:
        return hook_context.draft if preserve_failed_draft else current_draft
    if isinstance(invocation.value, type(current_draft)):
        return invocation.value
    return hook_context.draft


async def _emit_serial_transform(
    registry: HookRegistry,
    event_name: str,
    context: _TransformContext,
    *,
    copy_on_write: bool,
    preserve_failed_draft: bool,
    continue_on_cancelled: bool,
) -> _TransformDraft:
    current_draft = context.draft
    for hook in await _eligible_hooks(registry, event_name, context):
        hook_draft = deepcopy(current_draft) if copy_on_write else current_draft
        hook_context = cast("_TransformContext", _bind_hook_context(registry, hook, replace(context, draft=hook_draft)))
        try:
            invocation = await _invoke_hook(hook, hook_context)
        except asyncio.CancelledError:
            if not continue_on_cancelled:
                raise
            hook_context.logger.warning(
                "Hook execution cancelled during best-effort response transform",
                correlation_id=context.correlation_id,
            )
            continue
        current_draft = _next_transform_draft(
            current_draft,
            hook_context,
            invocation,
            preserve_failed_draft=preserve_failed_draft,
        )
    return current_draft
