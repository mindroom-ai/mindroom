"""MindRoom's tool-call policy around every tool call.

Plugin before-call, environment, and after-call hooks, the background-script approval gate, job and authority
checkpoints, durable call recording, timing, and failure records. The agent loop, voice calls, scheduled tool calls,
script runs, and the MCP gateway run it as a ``ToolMiddleware`` (``build_tool_hook_middleware``).
"""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from contextvars import ContextVar, copy_context
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import reduce
from itertools import islice
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit
from uuid import uuid4

from mindroom.agent_activity.classify import native_tool_reported_error
from mindroom.agent_activity.models import now_ms
from mindroom.agent_activity.recorder import (
    ActivityContext,
    activity_enabled,
    current_tool_activity_key,
    record_activity,
    tool_activity_scope,
)
from mindroom.agent_cli.shell_contract import SHELL_FUNCTION, is_shell_command
from mindroom.ai_policy import (
    agent_ai_policy_scope,
    refresh_active_ai_policy_scope,
    require_tags_allowed,
    restricted_ai_policy_scope,
)
from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.config.resolution import authored_tool_entries
from mindroom.egress_broker.env import egress_broker_enabled
from mindroom.hooks.context import (
    HookBindings,
    ToolAfterCallContext,
    ToolBeforeCallContext,
    ToolEnvironmentContext,
    ToolResultTransformContext,
)
from mindroom.hooks.execution import emit, emit_collect_environment, emit_gate, emit_tool_result_transform
from mindroom.hooks.types import (
    EVENT_TOOL_AFTER_CALL,
    EVENT_TOOL_BEFORE_BATCH,
    EVENT_TOOL_BEFORE_CALL,
    EVENT_TOOL_ENVIRONMENT,
    EVENT_TOOL_RESULT_TRANSFORM,
)
from mindroom.llm.request_context import current_llm_request_log_context
from mindroom.llm.runs import denial_note_for
from mindroom.logging_config import get_logger
from mindroom.oauth.providers import (
    OAuthConnectionRequired,
    is_oauth_connection_required_result,
    oauth_connection_required_payload,
)
from mindroom.redaction import REDACTED, redact_issued_tokens
from mindroom.secret_requests import secret_holder, temporary_secrets
from mindroom.timing import elapsed_ms_since, emit_timing_event
from mindroom.tool_jobs.control import job_checkpoint
from mindroom.tool_jobs.execution_authority import check_current_execution_authority
from mindroom.tool_system.call_record import record_call, tool_call_summary, tool_call_summary_only
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.declarations import is_ai_service_tool
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.progress import tool_progress_through
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import (
    current_execution_identity,
    current_plugins,
    custom_event_scope,
    live_runtime_config,
)
from mindroom.tool_system.tool_calls import ToolCallTiming, record_tool_failure, record_tool_success
from mindroom.tool_system.tool_environment import (
    ToolEnvironment,
    collected_primary_shell_broker_environment,
    collected_tool_environment,
)
from mindroom.tool_system.tool_function import (
    NATIVE_TOOL_FAILURE,
    ToolOutcome,
    ToolValue,
    check_turn_restrictions,
    is_output_error_receipt,
    observe_raw_tool_result,
    turn_restrictions_refusal,
)
from mindroom.tool_system.worker_proxy_client import to_json_compatible
from mindroom.turn_restrictions import TurnRestrictions

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
    from concurrent.futures import Executor
    from contextlib import AbstractContextManager

    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin, ToolApprovalDecision
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.registry import HookRegistry
    from mindroom.tool_system.invocation import ToolCall, ToolMiddleware, ToolNext
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "SyncToolCompletionTracker",
    "build_tool_hook_middleware",
    "check_external_tool_result",
    "dispatch_external_tool_hooks",
    "given_secret_masker",
    "implicit_tool_read_allowed",
    "mask_given_secret_text",
    "owned_sync_tool_completion",
    "resolve_tool_batch_hooks",
    "run_async_entrypoint_blocking_call",
    "run_sync_tool_entrypoint",
    "tool_hook_name",
    "track_sync_tool_completion",
]

_DECLINED_RESULT_TEMPLATE = (
    "[TOOL CALL DECLINED]\n"
    "Tool: {tool_name}\n"
    "Reason: {reason}\n\n"
    "Adjust your approach — try a different tool or different arguments."
)
_WITHHELD_RESULT_TEMPLATE = "The result of {tool_name} was withheld because a result check failed."
_ToolHookResult = Any


# The approval callback between before-call hooks and the tool body: the terminal decision for one automation origin.
type _ToolApprovalGate = Callable[[BackgroundScriptToolOrigin, str, dict[str, Any]], Awaitable[ToolApprovalDecision]]


logger = get_logger(__name__)
# A worker-only call can use conversation variables, but its broker environment comes from the worker proxy.
_PRIMARY_SHELL_COMMANDS = {("shell", "run_shell_command"), ("shell", "run_unsandboxed_shell_command")}
_SHELL_COMMANDS = _PRIMARY_SHELL_COMMANDS | {("shell", "run_worker_command")}


@dataclass(slots=True)
class _StartClaim:
    """Decide, once, whether a leaf's real work began before its call was cancelled."""

    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _started: bool = field(default=False, init=False)
    _cancelled_before_start: bool = field(default=False, init=False)

    def claim_start(self) -> bool:
        """Atomically claim actual entrypoint start against request cancellation."""
        with self._lock:
            if self._cancelled_before_start:
                return False
            self._started = True
            return True

    def cancel_before_start(self) -> bool:
        """Return whether cancellation won before the entrypoint began."""
        with self._lock:
            if self._started:
                return False
            self._cancelled_before_start = True
            return True


@dataclass(slots=True)
class SyncToolCompletionTracker:
    """Expose the context-bound synchronous leaf tasks of one tool call to its resource owner.

    The call's own synchronous entrypoint is a leaf, and so is each synchronous body or worker request that its code
    starts through other tools' callables, such as a plugin calling ``toolkit_functions``; they all share the call's
    executor and its owner.
    ``executor`` runs the entrypoint; ``None`` uses the event loop's default executor.
    An owner that supplies an executor also runs and retains the blocking call an async
    entrypoint offloads, such as a worker proxy request, so its capacity covers that thread.
    The owner makes it on its own event loop, the only one its leaves may start from.
    """

    executor: Executor | None = None
    _loop: asyncio.AbstractEventLoop = field(default_factory=asyncio.get_running_loop, init=False, repr=False)
    _leaves: list[tuple[_StartClaim, asyncio.Task[_ToolHookResult]]] = field(
        default_factory=list,
        init=False,
        repr=False,
    )
    _settled: bool = field(default=False, init=False, repr=False)

    def _track(self, claim: _StartClaim, task: asyncio.Task[_ToolHookResult]) -> None:
        """Hold one leaf for the owner, or keep it from ever starting once the owner has settled the call."""
        if not self._settled:
            self._leaves.append((claim, task))
        elif claim.cancel_before_start():
            task.cancel()

    def settle(self) -> list[asyncio.Task[_ToolHookResult]]:
        """End the call for its owner: no leaf starts from now on, and return the ones whose entrypoint began.

        Every owner calls this on every way its call ends, then waits for or retains what it returns.
        """
        self._settled = True
        started: list[asyncio.Task[_ToolHookResult]] = []
        for claim, task in self._leaves:
            if claim.cancel_before_start():
                task.cancel()
            else:
                started.append(task)
        return started


_SYNC_TOOL_COMPLETION_TRACKER: ContextVar[SyncToolCompletionTracker | None] = ContextVar(
    "mindroom_sync_tool_completion_tracker",
    default=None,
)


@contextmanager
def track_sync_tool_completion(tracker: SyncToolCompletionTracker | None) -> Iterator[None]:
    """Bind synchronous leaf completion ownership to one tool call."""
    token = _SYNC_TOOL_COMPLETION_TRACKER.set(tracker)
    try:
        yield
    finally:
        _SYNC_TOOL_COMPLETION_TRACKER.reset(token)


@asynccontextmanager
async def owned_sync_tool_completion(
    executor: Executor | None = None,
    *,
    reuse_existing: bool = False,
) -> AsyncIterator[None]:
    """Keep every synchronous body one call starts in this block until it finishes, even when the call is cancelled.

    The owner's resources then never go away under a body still running. A body's own failure already reached the
    call as its result, so waiting for it never raises again. Owners that hand their resources to a retained cleanup
    when cancelled, such as the MCP gateway and the script broker, track the bodies themselves instead.
    Reusing a surrounding owner preserves its executor and leaves settlement at its existing boundary.
    """
    if reuse_existing and _SYNC_TOOL_COMPLETION_TRACKER.get() is not None:
        yield
        return
    tracker = SyncToolCompletionTracker(executor=executor)
    try:
        with track_sync_tool_completion(tracker):
            yield
    finally:
        if started := tracker.settle():
            await wait_for_future_until_complete(asyncio.gather(*started, return_exceptions=True))


def tool_hook_name(function: ToolFunction) -> str:
    """Keep the historical shell policy name in plugin hooks, not in execution or audit records."""
    return SHELL_FUNCTION if is_shell_command(function.registered_toolkit, function.name) else function.name


@dataclass(frozen=True, slots=True, kw_only=True)
class _ResolvedToolContext:
    """Who a tool call runs for and what its hooks receive; the room, thread, and requester are its identity's."""

    execution_identity: ToolExecutionIdentity | None
    reply_to_event_id: str | None
    hooks: HookBindings
    config: Config
    runtime_paths: RuntimePaths
    correlation_id: str
    origin: BackgroundScriptToolOrigin | None
    turn_restrictions: TurnRestrictions
    message_received_depth: int = 0
    # Whether the reply the call runs in shows it; a call without a Matrix conversation runs in none.
    shown: bool = False
    turn_id: str | None = None
    parent_turn_id: str | None = None
    plugin_tool_name: str | None = None

    @property
    def current_config(self) -> Config:
        """Read the live runtime config, or fall back to the resolved snapshot when detached."""
        return live_runtime_config() or self.config

    def restriction_denial(self, function: ToolFunction, arguments: Mapping[str, Any]) -> str | None:
        return check_turn_restrictions(
            self.turn_restrictions,
            function=function,
            arguments=arguments,
            runtime_context=get_tool_runtime_context(),
        )

    @property
    def agent_name(self) -> str | None:
        return None if self.execution_identity is None else self.execution_identity.agent_name or None

    @property
    def room_id(self) -> str | None:
        return None if self.execution_identity is None else self.execution_identity.room_id

    @property
    def thread_id(self) -> str | None:
        identity = self.execution_identity
        return None if identity is None else identity.resolved_thread_id or identity.thread_id

    @property
    def requester_id(self) -> str | None:
        return None if self.execution_identity is None else self.execution_identity.requester_id

    @property
    def session_id(self) -> str | None:
        return None if self.execution_identity is None else self.execution_identity.session_id

    @property
    def channel(self) -> str | None:
        return None if self.execution_identity is None else self.execution_identity.channel

    def hook_context_kwargs(self, event_name: str) -> dict[str, Any]:
        """Return the fields every tool hook context of this call shares."""
        return {
            **self.hooks.context_kwargs(
                event_name,
                config=self.config,
                runtime_paths=self.runtime_paths,
                correlation_id=self.correlation_id,
            ),
            "turn_id": self.turn_id,
            "parent_turn_id": self.parent_turn_id,
            "agent_name": self.agent_name or "",
            "room_id": self.room_id,
            "requester_id": self.requester_id,
            "message_received_depth": self.message_received_depth,
        }

    def turn_hook_context_kwargs(self, event_name: str) -> dict[str, Any]:
        """Return the identity and bindings for hooks on tool calls and batches."""
        return {
            **self.hook_context_kwargs(event_name),
            "thread_id": self.thread_id,
            "session_id": self.session_id,
            "shown": self.shown,
        }

    def call_hook_context_kwargs(self, event_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Return the fields the before-call and after-call hook contexts of this call share."""
        return {**self.turn_hook_context_kwargs(event_name), "arguments": arguments}

    def custom_event_context_kwargs(self, event_name: str) -> dict[str, Any]:
        """Return a detached custom event's fields using the tool hooks' snapshot and attribution."""
        return self.hooks.context_kwargs(
            event_name,
            config=self.config,
            runtime_paths=self.runtime_paths,
            correlation_id=self.correlation_id,
        ) | {"room_id": self.room_id, "thread_id": self.thread_id, "sender_id": self.requester_id}

    def record_kwargs(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "channel": self.channel,
            "room_id": self.room_id,
            "thread_id": self.thread_id,
            "reply_to_event_id": self.reply_to_event_id,
            "requester_id": self.requester_id,
            "session_id": self.session_id,
            "correlation_id": self.correlation_id,
            "runtime_paths": self.runtime_paths,
            "origin": self.origin,
        }


def _correlation_id_for_runtime_context(
    runtime_context: ToolRuntimeContext | None,
    origin: BackgroundScriptToolOrigin | None,
) -> str:
    if origin is not None:
        return f"background-script:{origin.run_id}:{origin.call_id}"
    if runtime_context is not None and runtime_context.correlation_id:
        return runtime_context.correlation_id
    request_context = current_llm_request_log_context()
    correlation_id = request_context.get("correlation_id")
    if isinstance(correlation_id, str) and correlation_id:
        return correlation_id
    return "tool-hook:" + uuid4().hex


def _resolve_tool_context(
    identity: ToolExecutionIdentity | None,
    *,
    detached_hooks: Callable[[], HookBindings],
    config: Config,
    runtime_paths: RuntimePaths,
    origin: BackgroundScriptToolOrigin | None,
) -> _ResolvedToolContext:
    """Return what the hooks of a call for ``identity`` receive.

    A call in a Matrix conversation uses its context's hook bindings, config, and runtime paths together; a call
    without one uses any detached requester bindings or falls back to ``detached_hooks()`` from its runner.
    """
    context = get_tool_runtime_context()
    if context is not None:
        return _ResolvedToolContext(
            execution_identity=identity,
            reply_to_event_id=context.reply_to_event_id,
            hooks=context.hooks,
            config=context.config,
            runtime_paths=context.runtime_paths,
            correlation_id=_correlation_id_for_runtime_context(context, origin),
            origin=origin,
            message_received_depth=context.message_received_depth,
            turn_restrictions=context.turn_restrictions,
            shown=context.tool_calls_shown,
            turn_id=context.turn_id,
            parent_turn_id=context.parent_turn_id,
        )
    reply_to_event_id = current_llm_request_log_context().get("reply_to_event_id")
    detached = get_detached_requester_context()
    bindings = detached.hooks if detached is not None else None
    return _ResolvedToolContext(
        execution_identity=identity,
        reply_to_event_id=reply_to_event_id if isinstance(reply_to_event_id, str) else None,
        hooks=bindings or detached_hooks(),
        config=config,
        runtime_paths=runtime_paths,
        correlation_id=_correlation_id_for_runtime_context(None, origin),
        origin=origin,
        turn_restrictions=detached.turn_restrictions if detached else TurnRestrictions(),
    )


def resolve_tool_batch_hooks(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    identity: ToolExecutionIdentity | None,
    detached_registry: HookRegistry | None,
) -> _ResolvedToolContext | None:
    """Resolve batch hooks from the conversation or the registry already captured at tool assembly."""
    context = get_tool_runtime_context()
    registry = context.hooks.registry if context is not None else detached_registry
    if registry is None or not registry.has_hooks(EVENT_TOOL_BEFORE_BATCH):
        return None
    return _resolve_tool_context(
        current_execution_identity() or identity,
        detached_hooks=lambda: HookBindings(registry=registry),
        config=config,
        runtime_paths=runtime_paths,
        origin=None,
    )


def implicit_tool_read_allowed(
    function: ToolFunction,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    detached_registry: HookRegistry | None,
    live: Config | None,
    provider_facing: bool = False,
) -> bool:
    """Allow a read without a tool call only when no call policy could gate or transform its default result."""
    fallback = HookBindings() if detached_registry is None else HookBindings(registry=detached_registry)
    resolved = _resolve_tool_context(
        None,
        detached_hooks=lambda: fallback,
        config=config,
        runtime_paths=runtime_paths,
        origin=None,
    )
    events = (EVENT_TOOL_BEFORE_CALL, EVENT_TOOL_ENVIRONMENT, EVENT_TOOL_RESULT_TRANSFORM)
    if provider_facing:
        events = (*events, EVENT_TOOL_BEFORE_BATCH)
    if resolved.restriction_denial(function, {}) is not None or any(map(resolved.hooks.registry.has_hooks, events)):
        return False
    # Without pinned context hooks, also honor policies added since the tools were assembled.
    if resolved.hooks is fallback:
        return not any(map(config_plugins(live or config, runtime_paths).hooks.has_hooks, events))
    return True


async def run_sync_tool_entrypoint(
    call: Callable[[], _ToolHookResult],
    *,
    cancellation_boundary: Callable[[], asyncio.Future[None] | None] | None = None,
    executor: Executor | None = None,
) -> _ToolHookResult:
    """Run one synchronous tool call off the event loop, retained by any completion owner.

    An owner's dedicated executor takes precedence over the supplied executor.
    An explicit ``cancellation_boundary`` must prevent new owned work and return any owned work still settling.
    Only after that future (if any) completes may the owner stop tracking the call on cancellation.
    """
    tracker = _SYNC_TOOL_COMPLETION_TRACKER.get()
    if tracker is not None and tracker._loop is not asyncio.get_running_loop():
        # Code that runs its own event loop, as with asyncio.run, would start work its owner cannot hold.
        msg = (
            "A tool call cannot run a nested tool call on an event loop of its own; "
            "await it from the tool's async body."
        )
        raise RuntimeError(msg)
    claim = _StartClaim()

    def invoke() -> _ToolHookResult:
        if not claim.claim_start():
            raise asyncio.CancelledError
        return call()

    async def offload() -> _ToolHookResult:
        pool = tracker.executor if tracker is not None and tracker.executor is not None else executor
        return await asyncio.get_running_loop().run_in_executor(pool, copy_context().run, invoke)

    task = asyncio.create_task(offload(), name="sync-tool-entrypoint")
    if tracker is None:
        return await task
    tracker._track(claim, task)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if claim.cancel_before_start():
            task.cancel()
        elif cancellation_boundary is not None:
            # The call fences further owned work, and gives any work already dispatched a chance to settle.
            if boundary := cancellation_boundary():
                boundary.add_done_callback(lambda _: task.cancel())
            else:
                task.cancel()
        raise


async def run_async_entrypoint_blocking_call(
    call: Callable[[], _ToolHookResult],
    *,
    executor: Executor,
    cancellation_boundary: Callable[[], asyncio.Future[None] | None] | None = None,
) -> _ToolHookResult:
    """Run one blocking call that an async entrypoint offloads to ``executor``.

    A completion owner with a dedicated executor uses the synchronous handoff.
    Other calls keep prompt cancellation and leave the thread to finish alone.
    """
    tracker = _SYNC_TOOL_COMPLETION_TRACKER.get()
    if tracker is None or tracker.executor is None:
        return await asyncio.get_running_loop().run_in_executor(executor, copy_context().run, call)
    return await run_sync_tool_entrypoint(call, cancellation_boundary=cancellation_boundary)


def _answered_failure(result: _ToolHookResult) -> bool:
    """Return whether ``result`` is a failed ``ToolOutcome``, a failure the tool answered with instead of raising it."""
    return isinstance(result, ToolOutcome) and result.is_error


def _observed(result: _ToolHookResult) -> _ToolHookResult:
    """Return what the after-call hooks read for ``result``: a failed outcome's text, as for a call a hook declined.

    A tool that answers its own failure with a failed ``ToolOutcome``, as ``run_scheduled_call`` does, fails its call,
    while the after-call hooks read the text it answered with. The reply's record takes the outcome itself, and the
    tool-call log and the timing event record a failure, so they keep that the call failed.
    """
    return result.content if _answered_failure(result) else result


async def _call_recorded_tool(
    func: Callable[..., Awaitable[_ToolHookResult]],
    args: dict[str, Any],
    *,
    tool_name: str,
    agent_name: str | None,
) -> _ToolHookResult:
    """Run the tool, first recording the call where the work that makes it keeps its durable state."""
    finish_record = await record_call(tool_name, args)
    emit_timing_event("Tool hook dispatch timing", phase="tool_entry", tool_name=tool_name, agent_name=agent_name)
    try:
        result = await func(**args)
    except Exception as exc:
        # It ran and failed. A cancelled call stays started, since it may have taken effect.
        await finish_record(exc)
        raise
    await finish_record(result)
    return result


async def _emit_after_call(
    *,
    resolved_context: _ResolvedToolContext,
    arguments: dict[str, Any],
    tool_name: str,
    result: _ToolHookResult,
    error: BaseException | None,
    blocked: bool,
    duration_ms: float,
) -> None:
    after_context = ToolAfterCallContext(
        **resolved_context.call_hook_context_kwargs(EVENT_TOOL_AFTER_CALL, arguments),
        tool_name=resolved_context.plugin_tool_name or tool_name,
        result=result,
        error=error,
        blocked=blocked,
        duration_ms=duration_ms,
    )
    await emit(resolved_context.hooks.registry, EVENT_TOOL_AFTER_CALL, after_context)


def _checked_results(
    func: Callable[..., Awaitable[_ToolHookResult]],
    resolved_context: _ResolvedToolContext,
    arguments: dict[str, Any],
    tool_name: str,
) -> Callable[..., Awaitable[_ToolHookResult]]:
    """Wrap a call so its record only receives the checked result."""

    async def checked(**kwargs: Any) -> _ToolHookResult:  # noqa: ANN401 - the tool's own arguments
        return await _transform_result(await func(**kwargs), resolved_context, arguments, tool_name)

    return checked


async def _transform_result(
    result: _ToolHookResult,
    resolved: _ResolvedToolContext,
    arguments: dict[str, Any],
    tool_name: str,
) -> _ToolHookResult:
    checked, _ = await _transform_result_with_status(result, resolved, arguments, tool_name)
    return checked


async def _transform_result_with_status(
    result: _ToolHookResult,
    resolved: _ResolvedToolContext,
    arguments: dict[str, Any],
    tool_name: str,
) -> tuple[_ToolHookResult, bool]:
    """Apply the result-transform hooks to any return value, including a failed tool outcome.

    The status indicates a hook ran or the result was withheld.
    A ``ToolValue`` keeps its media and flags, but any hook that checks its text invalidates the separate, unchecked
    JSON. A rewrite also drops stale saved output.
    A control result, an OAuth connection prompt or an outcome that stops the run, is read after the call, so a hook
    can keep or withhold it but not rewrite it.
    """
    if isinstance(result, ToolOutcome) and result.refused_by == "turn_restrictions":
        return result, False
    text = result.content if isinstance(result, ToolValue) else str(result)
    stops = isinstance(result, ToolOutcome) and result.stop_after_call
    control = stops or is_oauth_connection_required_result(text if isinstance(result, ToolValue) else result)
    context = ToolResultTransformContext(
        **resolved.call_hook_context_kwargs(EVENT_TOOL_RESULT_TRANSFORM, arguments),
        tool_name=resolved.plugin_tool_name or tool_name,
        result=text,
    )
    transformed, hooks_ran = await emit_tool_result_transform(resolved.hooks.registry, context, rewritable=not control)
    if transformed is None:
        withheld = _WITHHELD_RESULT_TEMPLATE.format(tool_name=tool_name)
        return ToolOutcome(content=withheld, is_error=True, stop_after_call=stops), True
    if hooks_ran and isinstance(result, ToolValue) and result.structured_content is not None:
        result = replace(result, structured_content=None)
    if transformed == text:
        return result, hooks_ran
    if isinstance(result, ToolOutcome):
        return replace(result, content=transformed, saved_output=None), hooks_ran
    checked = replace(result, content=transformed) if isinstance(result, ToolValue) else transformed
    return checked, hooks_ran


async def _run_before_hooks(
    *,
    resolved_context: _ResolvedToolContext,
    arguments: dict[str, Any],
    tool_name: str,
) -> str | None:
    """Run the before-call hooks; return the declined result when one of them declines the call."""
    before_context = ToolBeforeCallContext(
        **resolved_context.call_hook_context_kwargs(EVENT_TOOL_BEFORE_CALL, arguments),
        tool_name=resolved_context.plugin_tool_name or tool_name,
    )
    before_hooks_started_at = time.perf_counter()
    emit_timing_event(
        "Tool hook dispatch timing",
        phase="before_hooks_start",
        tool_name=tool_name,
        agent_name=resolved_context.agent_name,
    )
    await emit_gate(resolved_context.hooks.registry, EVENT_TOOL_BEFORE_CALL, before_context)
    emit_timing_event(
        "Tool hook dispatch timing",
        phase="before_hooks_finish",
        tool_name=tool_name,
        agent_name=resolved_context.agent_name,
        declined=before_context.declined,
        duration_ms=elapsed_ms_since(before_hooks_started_at, clock=time.perf_counter, ndigits=2),
    )
    if not before_context.declined:
        return None
    return _DECLINED_RESULT_TEMPLATE.format(tool_name=tool_name, reason=before_context.decline_reason)


async def _collect_environment(
    *,
    resolved_context: _ResolvedToolContext,
    arguments: dict[str, Any],
    tool_name: str,
    registered_toolkit: str | None,
    timing: _ToolBridgeTiming,
) -> tuple[ToolEnvironment, str | None]:
    """Run the environment hooks once for the call, timed.

    Return the environment its shell commands get, and the declined result when one of the hooks declines the call.
    """
    started_at = time.perf_counter()
    context = ToolEnvironmentContext(
        **resolved_context.hook_context_kwargs(EVENT_TOOL_ENVIRONMENT),
        arguments=arguments,
        function_name=resolved_context.plugin_tool_name or tool_name,
        registered_toolkit=registered_toolkit,
    )
    environment = await emit_collect_environment(resolved_context.hooks.registry, context)
    timing.environment_hooks_ms = elapsed_ms_since(started_at, clock=time.perf_counter, ndigits=2)
    if not context.declined:
        return environment, None
    return environment, _DECLINED_RESULT_TEMPLATE.format(tool_name=tool_name, reason=context.decline_reason)


@dataclass(slots=True)
class _ToolBridgeTiming:
    started_at: float
    before_hooks_ms: float | None = None
    environment_hooks_ms: float | None = None
    tool_body_ms: float | None = None
    after_hooks_ms: float | None = None

    def result_ready(self) -> ToolCallTiming:
        """Return what tool_calls.jsonl stores once the result is ready; environment and after hooks stay debug events."""
        return ToolCallTiming(
            result_ready_ms=elapsed_ms_since(self.started_at, clock=time.perf_counter, ndigits=2),
            before_hooks_ms=self.before_hooks_ms,
            tool_body_ms=self.tool_body_ms,
        )

    def emit_finish(self, ready: ToolCallTiming, *, tool_name: str, agent_name: str | None, outcome: str) -> None:
        emit_timing_event(
            "Tool hook dispatch timing",
            phase="bridge_finish",
            tool_name=tool_name,
            agent_name=agent_name,
            outcome=outcome,
            before_hooks_ms=self.before_hooks_ms,
            environment_hooks_ms=self.environment_hooks_ms,
            tool_body_ms=self.tool_body_ms,
            result_ready_ms=ready.result_ready_ms,
            after_hooks_ms=self.after_hooks_ms,
            total_bridge_ms=elapsed_ms_since(self.started_at, clock=time.perf_counter, ndigits=2),
        )


def _answered_activity_diagnostic(result: object) -> str | None:
    observed = result.content if isinstance(result, ToolValue) else result
    with suppress(RecursionError):
        if is_oauth_connection_required_result(observed):
            return "OAuth connection required"
    if result is NATIVE_TOOL_FAILURE or _answered_failure(result):
        return "Tool reported an error"
    if is_output_error_receipt(observed):
        return "Tool output file error"
    return None


def _native_activity_failure(function: ToolFunction, result: object) -> bool:
    tool = function.builtin_origin or (function.registered_toolkit, function.name)
    return native_tool_reported_error(
        tool,
        result.content if isinstance(result, ToolValue) else result,
        is_builtin=tool[0] is not None and tool[0] in builtin_tool_registry().entries,
        registered_toolkit=function.registered_toolkit,
        failure_type=function.audit_failure_type,
    )


def _record_activity_answer(
    resolved: _ResolvedToolContext,
    function: ToolFunction,
    args: dict[str, Any],
    timing: ToolCallTiming,
    timestamp_ms: int,
    *,
    result: _ToolHookResult = None,
    error: BaseException | None = None,
    native_diagnostic: str | None = None,
) -> None:
    identity, key = resolved.execution_identity, current_tool_activity_key()
    if identity is None or key is None:
        return
    tool = function.builtin_origin or (function.registered_toolkit, function.name)
    is_builtin = tool[0] is not None and tool[0] in builtin_tool_registry().entries
    diagnostic = (
        type(error).__name__ if error is not None else native_diagnostic or _answered_activity_diagnostic(result)
    )
    # A call's room and event identify the invocation, not what the tool accessed. None of its arguments or
    # returned text can be assumed visible to that room's members, even after redaction.
    action = args.get("method" if tool[1] == "custom_api_request" else "action")
    record_activity(
        resolved.config,
        resolved.runtime_paths,
        ActivityContext(
            identity.agent_name,
            identity.requester_id,
            identity.room_id,
            resolved.thread_id,
            resolved.reply_to_event_id,
            (identity.recipient,),
        ),
        "tool",
        key,
        "failed" if diagnostic is not None else "completed",
        "Tool call failed" if diagnostic is not None else "Tool call completed",
        tool_name=function.name,
        canonical_tool_name=tool[1] if is_builtin else None,
        tool_action=action if isinstance(action, str) else None,
        error=diagnostic,
        duration_ms=round(timing.result_ready_ms),
        timestamp_ms=timestamp_ms,
        raw_status="interrupted" if isinstance(error, asyncio.CancelledError) else None,
    )


def _record_answer(
    tool_name: str,
    args: dict[str, Any],
    result: _ToolHookResult,
    timing: ToolCallTiming,
    resolved_context: _ResolvedToolContext,
) -> None:
    """Record a call that answered: a failed outcome always, as a failure; a success when LLM requests are logged."""
    summary_only = tool_call_summary_only()
    arguments = {} if summary_only else args
    if _answered_failure(result):
        record_tool_failure(
            tool_name=tool_name,
            arguments=arguments,
            error=tool_call_summary(failed=True) if summary_only else result.content,
            timing=timing,
            **resolved_context.record_kwargs(),
        )
        return
    if not resolved_context.current_config.debug.log_llm_requests:
        return
    record_tool_success(
        tool_name=tool_name,
        arguments=arguments,
        result=tool_call_summary(failed=False) if summary_only else result,
        timing=timing,
        **resolved_context.record_kwargs(),
    )


def _record_failure(
    tool_name: str,
    args: dict[str, Any],
    error: BaseException,
    timing: ToolCallTiming,
    resolved_context: _ResolvedToolContext,
    *,
    text_mask: Callable[[str], str],
) -> None:
    """Record and log a failed call; a record that cannot be written never masks the tool's own error."""
    summary_only = tool_call_summary_only()
    try:
        failure_record = record_tool_failure(
            tool_name=tool_name,
            arguments={} if summary_only else args,
            error=tool_call_summary(failed=True) if summary_only else error,
            timing=timing,
            text_mask=text_mask,
            **resolved_context.record_kwargs(),
        )
    except Exception:
        logger.exception(
            "Failed to record tool failure",
            tool_name=tool_name,
            correlation_id=resolved_context.correlation_id,
        )
        return
    logger.warning(
        "tool_call_failed",
        tool_name=tool_name,
        agent_name=resolved_context.agent_name,
        error_type=type(error).__name__ if summary_only else failure_record.error_type,
        error_message=failure_record.error_message,
        duration_ms=failure_record.duration_ms,
        correlation_id=resolved_context.correlation_id,
        channel=resolved_context.channel,
    )


def _authored_tool_overrides(config: Config, agent_name: str | None, toolkit: str) -> dict[str, object] | None:
    """Return the effective overrides of an offered toolkit, or None if it is no longer configured."""
    if agent_name is not None and agent_name not in config.agents:
        return None
    entries = (
        ((entry.name, entry.overrides) for entry in config.defaults.tools)
        if agent_name is None
        else ((entry.name, entry.tool_config_overrides) for entry in authored_tool_entries(config, agent_name))
    )
    expanded: dict[str, object] | None = None
    for name, overrides in entries:
        if name == toolkit:
            return overrides
        if toolkit in config.expand_tool_names([name]):
            expanded = {}  # An implied or preset toolkit does not inherit its owner's overrides.
    return expanded


def _require_live_ai_tool_policy(
    resolved_context: _ResolvedToolContext,
    registered_toolkit: str | None,
    construction_config: Config,
    live: Config,
) -> None:
    """Check live policy against the registered toolkit and its retained endpoint's tags."""
    policy = live.ai_policy
    if registered_toolkit is None or (policy is None and restricted_ai_policy_scope() is None):
        return
    tools = current_plugins(resolved_context.config, resolved_context.runtime_paths).tools
    if not is_ai_service_tool(registered_toolkit, tools.get(registered_toolkit)):
        return
    tags = policy.tool_tags.get(registered_toolkit, ()) if policy is not None else ()
    if live is not construction_config:
        old_policy = construction_config.ai_policy
        old_tags = old_policy.tool_tags.get(registered_toolkit, ()) if old_policy is not None else ()
        settings = _authored_tool_overrides(live, resolved_context.agent_name, registered_toolkit)
        unchanged = settings is not None and settings == _authored_tool_overrides(
            construction_config,
            resolved_context.agent_name,
            registered_toolkit,
        )
        tags = tuple(tag for tag in tags if tag in old_tags) if unchanged else ()
    require_tags_allowed(
        policy,
        purpose="ai_tool",
        destination=f"tools.{registered_toolkit}",
        tags=tags,
        site="ai_tool",
    )


@contextmanager
def _tool_ai_policy_scope(config: Config, agent_name: str | None) -> Iterator[None]:
    with (
        refresh_active_ai_policy_scope(config),
        agent_ai_policy_scope(config, agent_name) if agent_name else nullcontext(),
    ):
        yield


def _live_tool_ai_policy_scope(config: Config) -> AbstractContextManager[object]:
    identity = current_execution_identity()
    active = live_runtime_config() or (context.config if (context := get_tool_runtime_context()) else config)
    return _tool_ai_policy_scope(active, identity.agent_name if identity else None)


async def _execute_bridge(  # noqa: C901, PLR0915
    function: ToolFunction,
    func: Callable[..., Awaitable[_ToolHookResult]],
    args: dict[str, Any],
    resolved_context: _ResolvedToolContext,
    config: Config,
    approval_gate: _ToolApprovalGate | None,
    timing: _ToolBridgeTiming,
) -> _ToolHookResult:
    tool_name, registered_toolkit = function.name, function.registered_toolkit
    origin = resolved_context.origin
    admitted_config = resolved_context.current_config
    _require_live_ai_tool_policy(resolved_context, registered_toolkit, config, admitted_config)

    def restriction_refusal(arguments: Mapping[str, Any]) -> ToolOutcome | None:
        denial = resolved_context.restriction_denial(function, arguments)
        return turn_restrictions_refusal(function, denial) if denial is not None else None

    if (refusal := restriction_refusal(args)) is not None:
        return refusal
    hook_registry = resolved_context.hooks.registry
    has_before_hooks = hook_registry.has_hooks(EVENT_TOOL_BEFORE_CALL)
    has_after_hooks = hook_registry.has_hooks(EVENT_TOOL_AFTER_CALL)
    has_environment_hooks = hook_registry.has_hooks(EVENT_TOOL_ENVIRONMENT)
    has_transform_hooks = hook_registry.has_hooks(EVENT_TOOL_RESULT_TRANSFORM)
    emit_timing_event(
        "Tool hook dispatch timing",
        phase="bridge_entry",
        tool_name=tool_name,
        agent_name=resolved_context.agent_name,
        has_before_hooks=has_before_hooks,
        has_environment_hooks=has_environment_hooks,
        has_after_hooks=has_after_hooks,
    )
    # The hooks of one call share one copy of its arguments, made only when a hook runs.
    hook_arguments = (
        deepcopy(args) if has_before_hooks or has_after_hooks or has_environment_hooks or has_transform_hooks else {}
    )

    async def finish(
        outcome: str,
        ready: ToolCallTiming,
        *,
        result: _ToolHookResult = None,
        error: BaseException | None = None,
        blocked: bool = False,
    ) -> None:
        if has_after_hooks:
            after_hooks_started_at = time.perf_counter()
            await _emit_after_call(
                resolved_context=resolved_context,
                arguments=hook_arguments,
                tool_name=tool_name,
                result=result,
                error=error,
                blocked=blocked,
                duration_ms=ready.result_ready_ms,
            )
            timing.after_hooks_ms = elapsed_ms_since(after_hooks_started_at, clock=time.perf_counter, ndigits=2)
        timing.emit_finish(ready, tool_name=tool_name, agent_name=resolved_context.agent_name, outcome=outcome)

    started_ms = now_ms()
    native_diagnostic: str | None = None

    async def answer(result: _ToolHookResult, outcome: str) -> _ToolHookResult:
        ready = timing.result_ready()
        _record_activity_answer(
            resolved_context,
            function,
            args,
            ready,
            started_ms,
            result=result,
            native_diagnostic=native_diagnostic,
        )
        _record_answer(tool_name, args, result, ready, resolved_context)
        await finish(outcome, ready, result=_observed(result))
        return result

    async def decline(outcome: str, declined_result: str) -> ToolOutcome:
        await finish(outcome, timing.result_ready(), result=declined_result, blocked=True)
        # The call answers as failed, so the model reads the decline as one.
        return ToolOutcome(content=declined_result, is_error=True, refused_by="plugin_hook")

    if has_before_hooks:
        before_hooks_started_at = time.perf_counter()
        declined_result = await _run_before_hooks(
            resolved_context=resolved_context,
            arguments=hook_arguments,
            tool_name=tool_name,
        )
        timing.before_hooks_ms = elapsed_ms_since(before_hooks_started_at, clock=time.perf_counter, ndigits=2)
        if declined_result is not None:
            return await decline("blocked_before_hooks", declined_result)

    if origin is not None and approval_gate is not None:
        decision = await approval_gate(origin, tool_name, deepcopy(args))
        if not decision.approved:
            reason = denial_note_for(decision.reason)
            declined_result = _DECLINED_RESULT_TEMPLATE.format(tool_name=tool_name, reason=reason)
            await finish("blocked_approval", timing.result_ready(), result=declined_result, blocked=True)
            return ToolOutcome(content=reason, is_error=True, refused_by="approval")

    # Collected only once the call may run, so a hook computes values such as short-lived tokens just before the body,
    # and declines the call when it cannot.
    environment, declined_result = (
        await _collect_environment(
            resolved_context=resolved_context,
            arguments=hook_arguments,
            tool_name=tool_name,
            registered_toolkit=registered_toolkit,
            timing=timing,
        )
        if has_environment_hooks
        else (ToolEnvironment(), None)
    )
    if declined_result is not None:
        return await decline("blocked_environment_hooks", declined_result)
    # What the requester gave this conversation goes over the hooks' variables: it is the person's own answer.
    # Only a shell command gets it. A terminal started with it would keep it past its lifetime, for everyone who
    # types there.
    given = await _given_secrets(resolved_context.execution_identity, resolved_context.runtime_paths)
    if given and (registered_toolkit, tool_name) in _SHELL_COMMANDS:
        environment = environment.then(ToolEnvironment(values=given))
    # The egress broker's env goes over everything else, as the sandbox proxy puts it over a worker call's own.
    if (registered_toolkit, tool_name) in _PRIMARY_SHELL_COMMANDS and egress_broker_enabled(
        resolved_context.runtime_paths,
    ):
        broker_env = await _primary_shell_broker_environment(resolved_context)
        environment = environment.then(broker_env)
    else:
        broker_env = ToolEnvironment()

    # Refuse the tool body to work that was stopped, or lost its grant, while its hooks and approval ran.
    try:
        job_checkpoint()
        check_current_execution_authority(arguments=args)
    except BaseException as stopped:
        ready = timing.result_ready()
        _record_activity_answer(resolved_context, function, args, ready, started_ms, error=stopped)
        await finish("blocked_before_body", ready, error=stopped, blocked=True)
        raise

    # The broker puts its token in the proxy URL's username; its other environment values are not credentials.
    broker_token = urlsplit(broker_env.values.get("HTTPS_PROXY") or "").username
    masked_text = _given_secret_masker(given, broker_token=broker_token)

    track_activity = current_tool_activity_key() is not None
    raw_observed = False

    def observe_native_failure(result: object) -> None:
        nonlocal native_diagnostic, raw_observed
        if track_activity and native_diagnostic is None:
            native_diagnostic = _answered_activity_diagnostic(result)
            if native_diagnostic is None and not raw_observed and _native_activity_failure(function, result):
                native_diagnostic = "Tool reported an error"
        raw_observed = True

    masked = _without_given_secrets(func, masked_text, mask_structured=bool(given), observe=observe_native_failure)

    async def tool(**kwargs: Any) -> _ToolHookResult:  # noqa: ANN401 - the tool's own arguments
        live, agent_name = resolved_context.current_config, resolved_context.agent_name
        with (
            _tool_ai_policy_scope(live, agent_name),
            collected_tool_environment(environment),
            collected_primary_shell_broker_environment(broker_env),
        ):
            if live is not admitted_config:
                _require_live_ai_tool_policy(resolved_context, registered_toolkit, config, live)
            if (refusal := restriction_refusal(kwargs)) is not None:
                return refusal
            with observe_raw_tool_result(observe_native_failure if track_activity else None):
                return await masked(**kwargs)

    # The result-transform hooks check the masked result outside the call's environment, and the record gets what
    # they leave.
    recorded = _checked_results(tool, resolved_context, hook_arguments, tool_name) if has_transform_hooks else tool
    tool_body_started_at = time.perf_counter()
    try:
        result = await _call_recorded_tool(
            recorded,
            args,
            tool_name=tool_name,
            agent_name=resolved_context.agent_name,
        )
    except OAuthConnectionRequired as exc:
        timing.tool_body_ms = elapsed_ms_since(tool_body_started_at, clock=time.perf_counter, ndigits=2)
        return await answer(oauth_connection_required_payload(exc), "oauth_connection_required")
    except BaseException as error:
        timing.tool_body_ms = elapsed_ms_since(tool_body_started_at, clock=time.perf_counter, ndigits=2)
        ready = timing.result_ready()
        _record_activity_answer(
            resolved_context,
            function,
            args,
            ready,
            started_ms,
            error=error,
        )
        _record_failure(tool_name, args, error, ready, resolved_context, text_mask=masked_text)
        await finish("error", ready, error=error)
        raise
    timing.tool_body_ms = elapsed_ms_since(tool_body_started_at, clock=time.perf_counter, ndigits=2)
    return await answer(result, "error" if _answered_failure(result) else "success")


async def _primary_shell_broker_environment(resolved_context: _ResolvedToolContext) -> ToolEnvironment:
    """Return the egress broker's env for a shell call of an agent that uses the broker and runs its shell here.

    Empty for any other call, including one routed to a worker, which the sandbox proxy gives the env instead.
    """
    agent_name = resolved_context.agent_name
    if agent_name is None:
        return ToolEnvironment()
    # Deferred: the broker loads h11 and its TLS stack, which the slim tool registry must not import.
    from mindroom.egress_broker.service import execution_env_for_primary_shell  # noqa: PLC0415

    # The agent's tools are resolved and the credential store read, so off the event loop.
    return await asyncio.to_thread(
        execution_env_for_primary_shell,
        resolved_context.runtime_paths,
        config=resolved_context.config,
        agent_name=agent_name,
        execution_identity=resolved_context.execution_identity,
    )


async def _given_secrets(identity: ToolExecutionIdentity | None, runtime_paths: RuntimePaths) -> dict[str, str]:
    """Return the temporary secrets the call's requester gave its conversation, by variable name.

    Every call reads the store, so the read here touches no file; the store's first read after a start and the
    deletion of an expired value's file run in a thread.
    """
    holder = secret_holder(identity)
    if holder is None:
        return {}
    store = temporary_secrets()
    storage_root = runtime_paths.storage_root
    given = store.values_in_memory(holder, storage_root=storage_root)
    if given is None:
        given = await asyncio.to_thread(store.values, holder, storage_root=storage_root)
    return given


def _given_secret_masker(given: Mapping[str, str], *, broker_token: str | None = None) -> Callable[[str], str]:
    # Longest first, so a value that holds another leaves no tail beside the shorter one's mask.
    values = sorted((value for value in (*given.values(), broker_token) if value), key=len, reverse=True)
    if not values:
        return redact_issued_tokens

    def masked_text(text: str) -> str:
        # Recognize issued capabilities before an exact value can break up a token's spelling.
        return reduce(lambda current, value: current.replace(value, REDACTED), values, redact_issued_tokens(text))

    return masked_text


async def given_secret_masker(
    identity: ToolExecutionIdentity | None,
    runtime_paths: RuntimePaths,
) -> Callable[[str], str]:
    """Mask issued CLI and broker tokens and exact copies of active conversation secrets."""
    return _given_secret_masker(await _given_secrets(identity, runtime_paths))


async def mask_given_secret_text(text: str, identity: ToolExecutionIdentity, runtime_paths: RuntimePaths) -> str:
    """Mask one string using the conversation's current secrets."""
    return (await given_secret_masker(identity, runtime_paths))(text)


def _mask_tool_value(value: ToolValue, mask: Callable[[str], str], *, mask_structured: bool) -> ToolValue:
    content = mask(value.content)
    structured = _mask_tool_result(value.structured_content, mask, structured=True, mask_structured=mask_structured)
    if (
        isinstance(value, ToolOutcome)
        and (saved := _mask_tool_result(value.saved_output, mask, mask_structured=mask_structured))
        is not value.saved_output
    ):
        return replace(
            value,
            content=mask(str(saved)),
            saved_output=cast("dict[str, object]", saved),
            structured_content=structured,
        )
    if content is not value.content or structured is not value.structured_content:
        return replace(value, content=content, structured_content=structured)
    return value


def _mask_tool_mapping(
    result: dict[object, object],
    mask: Callable[[str], str],
    *,
    structured: bool,
    mask_structured: bool,
) -> dict[object, object]:
    # Copy only after the first change; clean JSON results keep their original containers.
    masked_key = mask if structured else redact_issued_tokens
    updated = None
    for index, (key, item) in enumerate(result.items()):
        safe_key = masked_key(key) if isinstance(key, str) else masked_key(str(key)) if structured else key
        safe_item = _mask_tool_result(item, mask, structured=structured, mask_structured=mask_structured)
        if updated is None and (safe_key is not key or safe_item is not item):
            updated = dict(islice(result.items(), index))
        if updated is not None:
            updated[safe_key] = safe_item
    return result if updated is None else updated


def _mask_tool_sequence(
    result: list[object] | tuple[object, ...],
    mask: Callable[[str], str],
    *,
    structured: bool,
    mask_structured: bool,
) -> list[object] | tuple[object, ...]:
    items = None
    for index, item in enumerate(result):
        safe_item = _mask_tool_result(item, mask, structured=structured, mask_structured=mask_structured)
        if safe_item is not item:
            if items is None:
                items = list(result)
            items[index] = safe_item
    if items is not None:
        return tuple(items) if isinstance(result, tuple) and not structured else items
    if structured and mask_structured and isinstance(result, tuple):
        return list(result)
    return result


def _mask_tool_result(
    result: object,
    mask: Callable[[str], str],
    *,
    mask_structured: bool,
    structured: bool = False,
) -> object:
    """Mask result text and, with given secrets, also treat explicit JSON numbers as potential credentials."""
    if isinstance(result, str):
        return mask(result)
    if isinstance(result, ToolValue):
        return _mask_tool_value(result, mask, mask_structured=mask_structured)
    if isinstance(result, dict):
        return _mask_tool_mapping(result, mask, structured=structured, mask_structured=mask_structured)
    if isinstance(result, list | tuple):
        return _mask_tool_sequence(result, mask, structured=structured, mask_structured=mask_structured)
    if structured:
        if type(result) in (int, float) and mask_structured:
            text = str(result)
            redacted = mask(text)
            if redacted != text:
                result = redacted
        elif result is not None and not isinstance(result, (bool, int, float)):
            result = _mask_tool_result(
                to_json_compatible(result),
                mask,
                structured=True,
                mask_structured=mask_structured,
            )
    return result


def _without_given_secrets(
    func: Callable[..., Awaitable[_ToolHookResult]],
    masked_text: Callable[[str], str],
    *,
    mask_structured: bool,
    observe: Callable[[object], None],
) -> Callable[..., Awaitable[_ToolHookResult]]:
    """Mask the conversation's secrets and issued tokens in what the tool shows, even across replies.

    Every call in the conversation is covered, since a later call may read what a command wrote. The call record,
    tool trace, hooks, and callers see masked text and results. Explicit structured results also mask keys and
    numbers; live reply frames see masked progress. Encoded secrets and files written in the workspace are not masked.
    """

    async def without_given_secrets(**arguments: Any) -> _ToolHookResult:  # noqa: ANN401 - the tool's own arguments
        try:
            with tool_progress_through(masked_text):
                result = await func(**arguments)
        except OAuthConnectionRequired:
            raise
        except Exception as error:
            text = str(error)
            redacted = masked_text(text)
            if redacted != text:
                raise RuntimeError(redacted) from None
            raise
        observe(result)
        return _mask_tool_result(result, masked_text, mask_structured=mask_structured)

    return without_given_secrets


def _resolve_external_tool_context(
    execution_identity: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    correlation_id: str | None = None,
) -> _ResolvedToolContext:
    resolved = _resolve_tool_context(
        execution_identity,
        detached_hooks=lambda: HookBindings(registry=current_plugins(config, runtime_paths).hooks),
        config=config,
        runtime_paths=runtime_paths,
        origin=None,
    )
    return replace(resolved, correlation_id=correlation_id) if correlation_id else resolved


async def check_external_tool_result(
    *,
    execution_identity: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    tool_name: str,
    arguments: dict[str, Any],
    result: str,
    correlation_id: str | None = None,
) -> tuple[str | ToolOutcome, bool]:
    """Check a durable tool result before journaling it and report whether hooks ran or withheld it."""
    resolved = _resolve_external_tool_context(execution_identity, config, runtime_paths, correlation_id=correlation_id)
    masker = await given_secret_masker(execution_identity, runtime_paths)
    masked = masker(result)
    if not resolved.hooks.registry.has_hooks(EVENT_TOOL_RESULT_TRANSFORM):
        return masked, False
    with custom_event_scope(resolved.hooks, resolved.custom_event_context_kwargs):
        checked, hooks_ran = await _transform_result_with_status(masked, resolved, deepcopy(arguments), tool_name)
    assert isinstance(checked, (str, ToolOutcome))
    return checked, hooks_ran


async def dispatch_external_tool_hooks(
    *,
    execution_identity: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    tool_name: str,
    arguments: dict[str, Any],
    before: bool,
    result: object = None,
    error: BaseException | None = None,
    blocked: bool = False,
    duration_ms: float = 0,
    registered_toolkit: str | None = None,
) -> str | None:
    """Dispatch one phase of a durable external tool, called by ``execution_identity``, through the ordinary hook policy.

    The phase selects its hooks as a call does; a phase without a Matrix conversation, such as one a restart recovers,
    uses the detached turn's plugins if pinned, otherwise the published plugins for ``config``. A before phase that
    names its ``registered_toolkit`` also asks the environment hooks, which may decline the call as before-call hooks
    may; what they set is not used.
    """
    resolved = _resolve_external_tool_context(execution_identity, config, runtime_paths)
    hook_registry = resolved.hooks.registry
    with custom_event_scope(resolved.hooks, resolved.custom_event_context_kwargs):
        if before:
            declined = None
            if hook_registry.has_hooks(EVENT_TOOL_BEFORE_CALL):
                declined = await _run_before_hooks(
                    resolved_context=resolved,
                    arguments=deepcopy(arguments),
                    tool_name=tool_name,
                )
            if declined is None and registered_toolkit is not None and hook_registry.has_hooks(EVENT_TOOL_ENVIRONMENT):
                _, declined = await _collect_environment(
                    resolved_context=resolved,
                    arguments=deepcopy(arguments),
                    tool_name=tool_name,
                    registered_toolkit=registered_toolkit,
                    timing=_ToolBridgeTiming(started_at=time.perf_counter()),
                )
            return declined
        if hook_registry.has_hooks(EVENT_TOOL_AFTER_CALL):
            await _emit_after_call(
                resolved_context=resolved,
                arguments=deepcopy(arguments),
                tool_name=tool_name,
                result=result,
                error=error,
                blocked=blocked,
                duration_ms=duration_ms,
            )
    return None


def build_tool_hook_middleware(
    detached_hooks: HookBindings,
    config: Config,
    runtime_paths: RuntimePaths,
    origin: BackgroundScriptToolOrigin | None = None,
    approval_gate: _ToolApprovalGate | None = None,
    *,
    record_activity: bool = True,
) -> ToolMiddleware:
    """Return the tool-call policy as the middleware around every tool call, in the loop and outside it.

    Each call runs as ``current_execution_identity()``. A call in a Matrix conversation uses its context's hook
    bindings, config, and runtime paths; a call without one uses ``detached_hooks``, ``config``, and
    ``runtime_paths``. The call reaches its entrypoint only through ``call_next``, so a plugin before-hook or
    environment hook that declines it, a revoked grant, or a Stop committed while the call was being recorded keeps
    the tool from running; a declined call returns a failed ``ToolOutcome`` with the decline's text,
    ``refused_by="plugin_hook"``. A background script's call passes its ``origin`` and the ``approval_gate`` that asks
    its requester; a call its requester denied returns a failed ``ToolOutcome`` with the denial's reason,
    ``refused_by="approval"``, without running. A call that may run collects its environment hooks once, and the shell
    commands it runs, locally or in a worker, get what they set. Gate-only callers can opt out of activity recording.
    """

    async def middleware(call: ToolCall, call_next: ToolNext) -> object:
        function, args = call.function, call.arguments

        async def run(**arguments: Any) -> object:  # noqa: ANN401 - the hook chain passes arguments as kwargs
            return await call_next(arguments)

        with _live_tool_ai_policy_scope(config):
            timing = _ToolBridgeTiming(started_at=time.perf_counter())
            job_checkpoint()
            resolved = _resolve_tool_context(
                current_execution_identity(),
                detached_hooks=lambda: detached_hooks,
                config=config,
                runtime_paths=runtime_paths,
                origin=origin,
            )
            if (hook_name := tool_hook_name(function)) != function.name:
                resolved = replace(resolved, plugin_tool_name=hook_name)
            key = None
            if record_activity and resolved.room_id and activity_enabled(resolved.runtime_paths):
                key = (
                    resolved.agent_name or "",
                    resolved.room_id,
                    call.context.run_id,
                    (origin.call_id if origin is not None else call.context.call_id) or uuid4().hex,
                )
            with tool_activity_scope(key), custom_event_scope(resolved.hooks, resolved.custom_event_context_kwargs):
                return await _execute_bridge(function, run, args, resolved, config, approval_gate, timing)

    return middleware
