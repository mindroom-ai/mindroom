"""Approved tool calls that a scheduled task stores and its agent later runs by reference.

The scheduling agent names a function its run offers. When the task fires, the agent calls
``run_scheduled_call`` with the task ID, and the stored call runs through that same live function under the
run's tool-call policy, so the turn's worker routing, credentials, file access, output files, and tool hooks all
apply. The requester's approval is spent once, and the stored arguments run as stored unless any arguments were
approved. An agent build that offers the scheduler binds its run's functions to every call it runs
(``bind_live_tools``); a scheduled call outside such a run finds nothing bound and runs nothing.
"""

from __future__ import annotations

import json
import time
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NoReturn

from mindroom.approval import manager as approval_manager
from mindroom.approval.tool_approval import resolve_tool_approval_approver
from mindroom.config.worker_backend import auxiliary_scratch_selected
from mindroom.delegation.state import is_delegate_toolkit_function
from mindroom.json_utils import has_only_finite_numbers, object_with_unique_keys
from mindroom.scheduling.errors import SchedulingError
from mindroom.tool_approval_grants import (
    ANY_ARGUMENTS,
    canonical_arguments,
    is_shell_toolkit,
    requires_exact_chat_navigation_approval,
    requires_exact_worker_approval,
    validate_chat_navigation_approval_target,
)
from mindroom.tool_system.invocation import run_tool_call
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_access import validate_tool_arguments
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome
from mindroom.tool_system.tool_hooks import owned_sync_tool_completion
from mindroom.tool_system.tool_schema import tool_parameters

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.scheduled_approvals import ScheduledCall, ScheduledCallRefusal
    from mindroom.tool_system.invocation import ToolCall, ToolCallContext, ToolMiddleware, ToolNext
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = [
    "SCHEDULED_CALL_READERS",
    "LiveFunction",
    "bind_live_tools",
    "prepare_scheduled_call",
    "run_scheduled_call",
    "unschedulable_reason",
]

# The scheduler's own functions are never a scheduled call; its runner spends approvals itself.
_SCHEDULER_TOOLKIT = "scheduler"
# The scheduler's functions that read the run's live functions: one stores a call to one, one runs it.
SCHEDULED_CALL_READERS = frozenset({"schedule_tool_call", "run_scheduled_call"})

_RUNTIME_NOT_READY = "the approval runtime is not ready"
_REFUSALS: dict[ScheduledCallRefusal, str] = {
    "missing": "this task has no stored call",
    "elsewhere": "the call belongs to another agent, conversation, or requester",
    "withdrawn": "its approval was withdrawn when the task was cancelled",
    "not_approved": "the requester has not approved it",
    "not_armed": "its approval is not active; it activates when the task fires",
    "used": "its approval was already used",
    "late": "it is more than 15 minutes from its scheduled time",
    "arguments": "the approval covers only the stored arguments; call it without arguments_json",
    "placement": "the approval no longer matches worker placement",
    "left_room": "the room membership changed since the call was approved",
}


# Refusals after which the requester can still approve the same call the ordinary way.
_ASK_INSTEAD: frozenset[ScheduledCallRefusal] = frozenset(
    {"not_approved", "not_armed", "late", "left_room", "placement"},
)


@dataclass(frozen=True, slots=True)
class LiveFunction:
    """One of a live agent's functions that a scheduled call can run, which names the toolkit it is offered from."""

    function: ToolFunction
    # A tool that asks for its own confirmation is approved only for the exact call the requester saw.
    authored_confirmation: bool

    @property
    def toolkit_name(self) -> str:
        """Return the authored toolkit the run offers the function from."""
        assert self.function.toolkit is not None, "a scheduled call runs only a function of a configured toolkit"
        return self.function.toolkit


@dataclass(frozen=True, slots=True)
class _LiveTools:
    """The functions one agent's run offers and how the run calls them.

    ``middleware`` is the run's tool-call policy, without the step that binds these, and ``context`` is the run's
    context for the call that is running, so a stored call runs exactly as the model's own call of it would.
    """

    functions: Mapping[str, ToolFunction]
    middleware: tuple[ToolMiddleware, ...]
    context: ToolCallContext


_LIVE_TOOLS: ContextVar[_LiveTools | None] = ContextVar("mindroom_scheduled_call_live_tools", default=None)


def bind_live_tools(
    functions: Mapping[str, ToolFunction],
    middleware: Sequence[ToolMiddleware],
    *,
    has_reader: bool = False,
    target_authority: ToolMiddleware | None = None,
) -> tuple[ToolMiddleware, ...]:
    """Return ``middleware`` behind a first step that shows each call the run's functions, for scheduled calls.

    ``functions`` are the permitted scheduling targets, by name; generated functions with no toolkit are not
    schedulable. Set ``has_reader`` when a scheduler reader is reachable outside ``functions``, including through a
    lazy CLI toolkit. A run with no scheduler reader gets ``middleware`` as it is. If supplied, ``target_authority``
    binds the stored call's own live grant without running job admission again.
    """
    rest = tuple(middleware)
    if not has_reader and SCHEDULED_CALL_READERS.isdisjoint(functions):
        return rest
    # The step binds the policy without itself: holding the policy that holds it would be a reference cycle, which
    # keeps all of the run's functions until the cyclic garbage collector runs.

    target_middleware = rest if target_authority is None else (target_authority, *rest)

    async def bind_live_functions(call: ToolCall, call_next: ToolNext) -> object:
        token = _LIVE_TOOLS.set(_LiveTools(functions=functions, middleware=target_middleware, context=call.context))
        try:
            return await call_next(call.arguments)
        finally:
            _LIVE_TOOLS.reset(token)

    return (bind_live_functions, *rest)


def _parse_arguments(text: str) -> dict[str, object] | str:
    """Parse strict JSON object arguments, or return why they are not usable."""

    def reject_constant(name: str) -> object:
        msg = f"{name} is not JSON"
        raise ValueError(msg)

    try:
        arguments = json.loads(text, object_pairs_hook=object_with_unique_keys, parse_constant=reject_constant)
    except ValueError as exc:
        return f"arguments_json is not valid JSON ({exc})"
    if not isinstance(arguments, dict):
        return "arguments_json must be a JSON object of the tool's arguments"
    if not has_only_finite_numbers(arguments):
        return "arguments_json must not contain non-finite numbers"
    return arguments


def unschedulable_reason(
    tool_name: str,
    function: ToolFunction | None,
    *,
    stored_toolkit: str | None = None,
) -> str | None:
    """Return why a live function cannot run in a scheduled call, or None if it can."""
    if function is None or function.toolkit in {None, _SCHEDULER_TOOLKIT}:
        return f"`{tool_name}` is not one of this agent's tools in this conversation"
    if stored_toolkit is not None and function.toolkit != stored_toolkit:
        return f"`{tool_name}` now comes from another toolkit than the one the call was stored for"
    if function.requires_native_run or is_delegate_toolkit_function(function) or function.controls_run:
        return f"`{tool_name}` needs live input or conversation control, so it cannot run as a scheduled call"
    if function.require_explicit_approval:
        return f"`{tool_name}` requires explicit in-turn approval, so it cannot run as a scheduled call"
    if function.reviews_in_job:
        return f"`{tool_name}` requires a live managed conversation job, so it cannot run as a scheduled call"
    return None


def _resolve_live_function(
    live: _LiveTools | None,
    tool_name: str,
    runtime_paths: RuntimePaths,
    toolkit_name: str | None = None,
) -> LiveFunction | str:
    """Find the function a scheduled call can run, the one the run offers by that name, or return why it cannot."""
    function = None if live is None else live.functions.get(tool_name)
    if (reason := unschedulable_reason(tool_name, function, stored_toolkit=toolkit_name)) is not None:
        return reason
    assert function is not None
    if requires_exact_worker_approval(function.name, function.registered_toolkit) and auxiliary_scratch_selected(
        runtime_paths,
    ):
        return "Auxiliary scratch worker commands require a direct human reply and cannot run as a scheduled call."
    return LiveFunction(
        function=function,
        authored_confirmation=function.gate is ToolGate.CONFIRM,
    )


def prepare_scheduled_call(
    tool_name: str,
    arguments_json: str,
    *,
    runtime_paths: RuntimePaths,
) -> tuple[LiveFunction, dict[str, object]]:
    """Resolve the function and arguments a new scheduled call stores, or raise why it cannot."""
    resolved = _resolve_live_function(_LIVE_TOOLS.get(), tool_name, runtime_paths)
    if isinstance(resolved, str):
        _raise_unschedulable(resolved)
    arguments = _parse_arguments(arguments_json)
    if isinstance(arguments, str):
        _raise_unschedulable(arguments)
    invalid = _invalid_arguments(resolved.function, arguments)
    if invalid is not None:
        _raise_unschedulable(invalid)
    return resolved, arguments


async def run_scheduled_call(  # noqa: C901, PLR0911 - one refusal per broken condition
    context: ToolRuntimeContext,
    task_id: str,
    arguments_json: str | None,
) -> object:
    """Spend a scheduled task's approval once and run its stored call in this turn.

    Returns the stored call's own result, or a failed outcome saying why it did not run or how it failed.
    """
    live = _LIVE_TOOLS.get()
    if live is None or context.agent_name not in context.config.agents:
        return _refused(task_id, "scheduled calls run only in their agent's own conversation turn")
    manager = approval_manager.get_approval_store()
    if manager is None:
        return _refused(task_id, _RUNTIME_NOT_READY)
    call = await manager.scheduled_call(task_id)
    if call is None:
        return _refused(task_id, _REFUSALS["missing"])
    prepared = _prepare_run(context, call, live, arguments_json)
    if isinstance(prepared, str):
        return _refused(task_id, prepared)
    function, arguments_text, approver_id = prepared
    claimed = await manager.claim_scheduled_call(call, arguments_json=arguments_text, approver_user_id=approver_id)
    if claimed is None:
        return _refused(task_id, _RUNTIME_NOT_READY)
    if isinstance(claimed, str):
        if claimed in _ASK_INSTEAD and time.time_ns() >= call.execute_at_ns:
            # Once its time has come, the call can still go ahead the ordinary way, with an approval card now.
            return _refused(
                task_id,
                _REFUSALS[claimed],
                advice=f" To ask the requester to approve it now, call `{call.tool_name}` with these arguments: "
                f"{call.arguments_json}",
            )
        if claimed in _ASK_INSTEAD:
            return _refused(task_id, f"{_REFUSALS[claimed]}; it runs when its task fires")
        return _refused(task_id, _REFUSALS[claimed])
    # The approval is spent; a call interrupted from here leaves its outcome unknown and is never retried.
    # The run's tool-call policy owns every synchronous body the call starts until it finishes. The reply shows only
    # this runner's call, never the stored call or its arguments, so its hooks read it as hidden.
    # The reply reports the stored call's result; it cannot replace the approved action.
    call_context = replace(live.context, call_id=f"scheduled-{task_id}")
    if requires_exact_worker_approval(claimed.tool_name, function.registered_toolkit):
        if claimed.placement_digest is None:
            await manager.record_scheduled_call_outcome(task_id, "failed")
            return _refused(task_id, _REFUSALS["placement"])
        call_context = replace(call_context, human_approved=True, approved_worker_digest=claimed.placement_digest)
        # The spent exact approval, not a second job approval, is what admission must check.
        function = replace(function, gate=None)
    async with owned_sync_tool_completion():
        with tool_runtime_context(replace(context, tool_calls_shown=False, _matrix_reply_available=False)):
            result = await run_tool_call(
                function,
                json.loads(arguments_text),
                call_context,
                middleware=live.middleware,
            )
    await manager.record_scheduled_call_outcome(task_id, "completed" if result.succeeded else "failed")
    if result.error is not None:
        return ToolOutcome(content=f"❌ Scheduled call `{task_id}` failed: {result.failure_text}", is_error=True)
    # A call the policy refused, or one its tool answered as failed, fails this runner's own call with that outcome.
    return result.value


def _prepare_run(  # noqa: PLR0911 - one refusal per broken condition
    context: ToolRuntimeContext,
    call: ScheduledCall,
    live: _LiveTools,
    arguments_json: str | None,
) -> tuple[ToolFunction, str, str] | str:
    """Check a claim request before spending anything: who asks, the live function, and the arguments."""
    if (call.room_id, call.thread_id, call.requester_id, call.agent_name) != (
        context.room_id,
        context.resolved_thread_id,
        context.requester_id,
        context.agent_name,
    ):
        return _REFUSALS["elsewhere"]
    arguments_text = call.arguments_json
    arguments = json.loads(arguments_text)
    # LEGACY_COMPAT: Scheduled named shell selectors must be re-approved, never translated.
    # Legacy format: a stored shell.run_shell_command call with a non-null worker selector, including any-arguments scope.
    # Last legacy release: v2026.12.580 still writes this format; the explicit worker-command release replaces it.
    # Handling: Refuse the original call before validating any override or spending its approval.
    # Coverage: tests/test_scheduled_tool_approval.py::test_retired_named_shell_schedule_refuses_without_spending_approval.
    if (
        call.tool_name == "run_shell_command"
        and is_shell_toolkit(call.toolkit_name)
        and arguments.get("worker") is not None
    ):
        return "cancel this legacy schedule, reschedule it with `run_worker_command` and obtain fresh approval"
    resolved = _resolve_live_function(live, call.tool_name, context.runtime_paths, call.toolkit_name)
    if isinstance(resolved, str):
        return resolved
    if arguments_json is not None:
        replacement = _parse_arguments(arguments_json)
        if isinstance(replacement, str):
            return replacement
        arguments = replacement
        arguments_text = canonical_arguments(arguments)
        if arguments_text != call.arguments_json and (
            call.approved_scope != ANY_ARGUMENTS
            or resolved.authored_confirmation
            or requires_exact_chat_navigation_approval(
                context.current_config,
                call.tool_name,
                arguments,
                resolved.function.registered_toolkit or call.toolkit_name,
            )
        ):
            return _REFUSALS["arguments"]
    invalid = _invalid_arguments(resolved.function, arguments)
    if invalid is not None:
        return invalid
    approver_id = resolve_tool_approval_approver(context.config, context.runtime_paths, call.requester_id)
    if approver_id is None:
        return "only a human requester's approval can run a scheduled call"
    return resolved.function, arguments_text, approver_id


def _hidden_entrypoint_arguments_valid(
    function: ToolFunction,
    arguments: dict[str, object],
    hidden_names: set[str],
) -> bool:
    """Return whether declared compat keys omitted from an open offered schema fit the entrypoint's parameters."""
    if not callable(function.entrypoint):
        return False
    try:
        derived = tool_parameters(function.entrypoint)
    except (NameError, TypeError, ValueError):
        return False
    derived_properties = derived.get("properties", {})
    if not hidden_names <= set(derived_properties):
        return False
    try:
        validate_tool_arguments(
            {"type": "object", "properties": {name: derived_properties[name] for name in hidden_names}},
            {name: arguments[name] for name in hidden_names},
            nullable_optional_parameters=function.nullable_optional_parameters,
        )
    except ValueError:
        return False
    return True


def _invalid_arguments(function: ToolFunction, arguments: dict[str, object]) -> str | None:
    """Return why arguments do not fit the function's current schema or catalog, or None."""
    schema = dict(function.parameters)
    unknown = set(arguments) - set(schema.get("properties", {}))
    try:
        validate_tool_arguments(function, arguments)
    except ValueError:
        return "the arguments do not match the tool's current parameters"
    # Tool entrypoints reject arguments they do not take, which would fail only after the approval is spent.
    # Open schemas that hide legacy or capability-gated kwargs opt them in via ``compat_parameters`` so stored
    # calls validate against the entrypoint without reopening parameters hidden because an action was disabled.
    if (
        unknown
        and schema.get("additionalProperties") is not True
        and not (
            unknown <= function.compat_parameters and _hidden_entrypoint_arguments_valid(function, arguments, unknown)
        )
    ):
        return "the arguments do not match the tool's current parameters"
    if function.registered_toolkit == "chat_ui":
        try:
            validate_chat_navigation_approval_target(function.name, arguments)
        except ValueError:
            return "the arguments do not match the Chat destination catalog"
    return None


def _refused(task_id: str, reason: str, *, advice: str = "") -> ToolOutcome:
    """Answer a scheduled call that did not run as a failed call, which Claude and Gemini read as a failure."""
    return ToolOutcome(content=f"❌ Scheduled call `{task_id}` did not run: {reason}.{advice}", is_error=True)


def _raise_unschedulable(reason: str) -> NoReturn:
    msg = f"{reason}."
    raise SchedulingError(msg)
