"""Direct execution broker for governed background-script tool calls."""

from __future__ import annotations

import asyncio
import hmac
import inspect
import json
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from threading import Event
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import ConfigDict, ValidationError
from pydantic.experimental.arguments_schema import generate_arguments_schema
from pydantic_core import ArgsKwargs, SchemaValidator

from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.approval.tool_approval import (
    BackgroundScriptToolOrigin,
    ToolApprovalDecision,
    ToolApprovalScriptError,
    evaluate_tool_approval,
    toolkit_approval_alias,
)
from mindroom.background_tasks import create_background_task, run_blocking_until_complete, run_coroutine_until_complete
from mindroom.cancellation import request_task_cancel
from mindroom.config.worker_backend import auxiliary_scratch_selected
from mindroom.failure_text import failure_text
from mindroom.runtime_resolution import resolve_agent_execution
from mindroom.script_runs.faults import hold
from mindroom.script_runs.launch_contract import digest_arguments
from mindroom.script_runs.models import (
    ScriptCallClaim,
    ScriptCallRecord,
    ScriptCallState,
    ScriptRunRecord,
    ScriptToolGrant,
    script_worker_key_for_run,
    utc_timestamp,
)
from mindroom.script_runs.policy import resolve_current_script_tool
from mindroom.script_runs.reasons import WORKFLOW_AUTO_RESUME_REASONS
from mindroom.script_runs.store import (
    ScriptCallConflictError,
    ScriptCallNotFoundError,
    ScriptCapabilityError,
    ScriptReceiptTooLargeError,
    ScriptRunNotFoundError,
    ScriptRunStore,
    script_capability_hash,
)
from mindroom.tool_jobs.resources import ExecutionResourceReference, current_response_resources
from mindroom.tool_system.authoring import tool_mark
from mindroom.tool_system.automation_approval import NEVER_PREAPPROVE_TOOLKITS, build_automation_approval_config
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.invocation import (
    DETACHED_SESSION_ID,
    CallResult,
    ToolCall,
    ToolCallContext,
    ToolNext,
    client_tool_result,
    run_tool_call,
)
from mindroom.tool_system.progress import structured_tool_result
from mindroom.tool_system.runtime_context import DetachedToolRuntime, tool_execution_scope
from mindroom.tool_system.tool_access import InvalidToolArgumentsError, validate_tool_arguments
from mindroom.tool_system.tool_calls import sanitize_failure_text
from mindroom.tool_system.tool_function import (
    OUTPUT_PATH_ARGUMENT,
    SERVICE_ARGUMENT,
    ToolGate,
    ToolOutcome,
    check_turn_restrictions,
    read_service,
    turn_restrictions_refusal,
)
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkit_connections import (
    RetainedToolkitCleanups,
    run_toolkit_lifecycle,
    toolkit_call_lifetime,
)
from mindroom.tool_system.toolkits import model_arguments, requires_connect, toolkit_worker_stand_ins
from mindroom.tool_system.worker_proxy_client import to_json_compatible
from mindroom.tool_system.worker_routing import (
    ResolvedWorkerTarget,
    build_agent_toolkit_worker_target,
    durable_conversation_scope,
    parse_tool_execution_identity_payload,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from mindroom.config.main import Config
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.runtime_context import ToolExecutionContext, ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = [
    "ScriptBrokerAuthenticationError",
    "ScriptCallPreparationPendingError",
    "ScriptCheckTickSlot",
    "ScriptRuntimeResolver",
    "ScriptRuntimeUnavailableError",
    "ScriptRuntimeWorkerAuthority",
    "ScriptToolBroker",
    "ScriptToolCallRequest",
    "WorkflowAttemptRevokedError",
    "drain_script_tool_cleanup",
    "script_check_receipt_error_code",
]

_CALL_UNAVAILABLE = "Background script call is unavailable."


@dataclass(frozen=True, slots=True)
class _WorkflowCall:
    """Per-task broker context for a workflow attempt's call; absent for plain script calls."""

    waits: Callable[[str | None], Awaitable[object]] | None = None
    gate_only: bool = False
    bare: bool = False
    placed_shell: bool = False


_WORKFLOW_CALL: ContextVar[_WorkflowCall | None] = ContextVar("workflow_call", default=None)
_OWNER_RUNTIME_UNAVAILABLE = "Background script owner runtime is temporarily unavailable."
_INDETERMINATE_ERROR = {
    "kind": "indeterminate",
    "message": "The call was accepted, but its terminal result cannot be determined safely.",
    "retryable": False,
}
_REVOKED_GRANT_MESSAGE = "The requested tool is no longer available to this script run."
_REVOKED_GRANT_ERROR = {
    "kind": "capability_revoked",
    "message": _REVOKED_GRANT_MESSAGE,
    "retryable": False,
}
_INVALID_RESULT_ERROR = {
    "kind": "invalid_tool_result",
    "message": "The tool returned a result that cannot be represented as strict JSON.",
    "retryable": False,
}
_INVALID_TOOL_ARGUMENTS_KIND = "invalid_tool_arguments"
_SCRIPT_CHECK_RECEIPT_ERROR_CODES = {
    _INVALID_TOOL_ARGUMENTS_KIND: "tool_call_invalid",
    "approval_denied": "approval_required",
    "approval_evaluation_failed": "approval_evaluation_failed",
    "capability_revoked": "tool_denied",
    "tool_denied": "tool_denied",
}
_RESULT_TOO_LARGE_ERROR = {
    "kind": "result_too_large",
    "message": "The tool result exceeds the background receipt size limit.",
    "retryable": False,
}


class ScriptBrokerAuthenticationError(ValueError):
    """Raised when a gateway capability cannot be authenticated safely."""


class WorkflowAttemptRevokedError(ScriptBrokerAuthenticationError):
    """Raised for the verified capability of a workflow attempt that takes no more calls: its process is to exit."""


class ScriptCallPreparationPendingError(RuntimeError):
    """Raised when a call is still authenticating and has no durable claim yet."""


class ScriptRuntimeUnavailableError(RuntimeError):
    """Raised when valid durable authority cannot be checked against a live bot yet."""


class ScriptRuntimeResolver(Protocol):
    """Resolve live runtime and approval services for one durable script owner."""

    def is_authorized(self, run: ScriptRunRecord, *, config: Config | None = None) -> bool | None:
        """Return allowed, denied, or unavailable live room-and-agent authority."""
        ...

    def resolve(self, run: ScriptRunRecord, *, correlation_id: str) -> ToolExecutionContext:
        """Rebuild the live context for the durable run owner."""
        ...

    def resolve_worker_authority(
        self,
        run: ScriptRunRecord,
        *,
        context: ToolExecutionContext,
    ) -> ScriptRuntimeWorkerAuthority:
        """Resolve the live worker allocation and context-derived routing authority."""
        ...

    async def request_approval(
        self,
        *,
        origin: BackgroundScriptToolOrigin,
        context: ToolRuntimeContext,
        grant: ScriptToolGrant,
        arguments: dict[str, object],
        timeout_seconds: float,
    ) -> ToolApprovalDecision:
        """Await the bound requester's normal approval decision."""
        ...

    async def settle_approval(self, origin: BackgroundScriptToolOrigin, *, reason: str) -> None:
        """Settle an exact approval whose broker ownership ended indeterminately."""
        ...

    async def settle_run_approvals(self, run_id: str, *, reason: str) -> None:
        """Settle only pending approvals after the run's broker ownership ends."""
        ...


class _BackgroundApprovalGate(Protocol):
    async def __call__(
        self,
        origin: BackgroundScriptToolOrigin,
        tool_name: str,
        arguments: dict[str, object],
    ) -> ToolApprovalDecision: ...


@dataclass(frozen=True, slots=True)
class ScriptRuntimeWorkerAuthority:
    """Live worker authority independently resolved for a durable script run."""

    worker_id: str | None
    local_unsafe: bool
    worker_target: ResolvedWorkerTarget


@dataclass(frozen=True, slots=True)
class _PreparedExecution:
    context: ToolExecutionContext
    correlation_id: str
    source_config: Config
    toolkit: Toolkit
    function: ToolFunction
    approval_config: Config


class _CurrentGrantRevokedError(ValueError):
    """Raised when a launch grant is absent from the current live surface."""


class _AuthorityMismatchError(ValueError):
    """Raised when live script runtime authority disagrees with the durable run owner."""


class _InvalidToolResultError(ValueError):
    """Raised when a successful tool result is not strict JSON data."""


@dataclass(slots=True)
class ScriptCheckTickSlot:
    """In-memory mailbox for one active scheduled script_check tick."""

    source: str
    source_digest: str
    initial_state: dict[str, object]
    done: asyncio.Event = field(default_factory=asyncio.Event)
    submitted: bool = False
    payload_digest: str | None = None
    result: object = None
    state: dict[str, object] | None = None
    state_changed: bool = False
    error: str | None = None
    approval_denied: bool = False
    approval_evaluation_error: str | None = None
    tool_error_code: str | None = None
    tool_denied: bool = False
    denial_error: str | None = None


def script_check_receipt_error_code(receipt: ScriptCallRecord) -> str | None:
    """Classify the tool receipt whose error escaped the check."""
    if receipt.state is ScriptCallState.FAILED and isinstance(receipt.error, dict):
        kind = receipt.error.get("kind")
        if isinstance(kind, str):
            return _SCRIPT_CHECK_RECEIPT_ERROR_CODES.get(kind)
    return None


@dataclass(frozen=True, slots=True)
class ScriptToolCallRequest:
    """One token-free request for a stable logical tool call."""

    run_id: str
    call_id: str
    grant: ScriptToolGrant
    arguments: dict[str, object]
    structured_shell: bool = False

    @property
    def arguments_digest(self) -> str:
        """Return the canonical immutable digest claimed before execution."""
        return digest_arguments(self.arguments, structured_shell=self.structured_shell)


def _background_origin(run: ScriptRunRecord, call: ScriptCallRecord) -> BackgroundScriptToolOrigin:
    return BackgroundScriptToolOrigin(
        run_id=run.run_id,
        call_id=call.call_id,
        requester_id=run.owner_user_id,
        toolkit_name=call.grant.toolkit_name,
        function_name=call.grant.function_name,
    )


@dataclass(slots=True)
class ScriptToolBroker:
    """Execute stable script calls through the ordinary registered-tool path."""

    store: ScriptRunStore
    runtime_resolver: ScriptRuntimeResolver
    _tasks: dict[tuple[str, str], asyncio.Task[ScriptCallRecord]] = field(default_factory=dict, init=False)
    _preparing: dict[tuple[str, str], int] = field(default_factory=dict, init=False)
    _preparation_changed: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    # Plain script calls serialize per run; workflow attempts enforce concurrency in WorkflowEngine.
    _run_locks: dict[str, asyncio.Lock] = field(default_factory=dict, init=False)
    _cleanups: RetainedToolkitCleanups = field(
        default_factory=lambda: RetainedToolkitCleanups(failure_event="script_tool_cleanup_failed"),
        init=False,
    )
    _call_admission_open: Event = field(default_factory=Event, init=False)
    _check_ticks: dict[str, ScriptCheckTickSlot] = field(default_factory=dict, init=False)

    def open_call_admission(self) -> None:
        """Allow new call claims only after lifecycle startup cleanup completes."""
        self._call_admission_open.set()

    def close_call_admission(self) -> None:
        """Reject new call claims before lifecycle authority changes begin."""
        self._call_admission_open.clear()

    def _require_call_admission(self) -> None:
        if not self._call_admission_open.is_set():
            raise ScriptRuntimeUnavailableError(_CALL_UNAVAILABLE)

    def _live_authorization(self, run: ScriptRunRecord, *, config: Config | None = None) -> bool:
        authorization_state = self.runtime_resolver.is_authorized(run, config=config)
        if authorization_state is None:
            raise ScriptRuntimeUnavailableError(_OWNER_RUNTIME_UNAVAILABLE)
        return authorization_state

    def _claim_authenticated_call(
        self,
        request: ScriptToolCallRequest,
        authorization: str | None,
        authenticated: bool,
    ) -> ScriptCallClaim:
        if not authenticated:
            self._authenticate_plain(request.run_id, authorization)
        self._require_call_admission()
        if authenticated and not request.grant.toolkit_name:
            raise ScriptBrokerAuthenticationError(_CALL_UNAVAILABLE)
        return self.store.claim_call(
            run_id=request.run_id,
            call_id=request.call_id,
            grant=request.grant,
            arguments_digest=request.arguments_digest,
        )

    async def _accept_prepared_call(
        self,
        request: ScriptToolCallRequest,
        *,
        authorization: str | None,
        authenticated: bool = False,
    ) -> ScriptCallRecord:
        key = (request.run_id, request.call_id)
        self._preparing[key] = self._preparing.get(key, 0) + 1
        preparation_finished = False
        resource_ref: ExecutionResourceReference | None = None
        handed_off = False
        try:
            resource_ref = _acquire_response_resource_ref()
            claim = await asyncio.to_thread(self._claim_authenticated_call, request, authorization, authenticated)
            call = claim.call

            if claim.created and not self._call_admission_open.is_set():
                return await asyncio.to_thread(
                    self.store.settle_orphaned_call,
                    run_id=call.run_id,
                    call_id=call.call_id,
                    error=_INDETERMINATE_ERROR,
                )

            if not claim.created:
                owned_elsewhere = self._call_is_owned(key, exclude_current_preparation=True)
                self._finish_preparation(key)
                preparation_finished = True
                if call.state is ScriptCallState.PENDING and not owned_elsewhere:
                    return await asyncio.to_thread(
                        self.store.settle_orphaned_call,
                        run_id=call.run_id,
                        call_id=call.call_id,
                        error=_INDETERMINATE_ERROR,
                    )
                return call

            task = asyncio.create_task(
                self._execute_claimed_call(call, request, resource_ref=resource_ref),
                name=f"script-tool:{call.run_id}:{call.call_id}",
            )
            handed_off = True
            self._tasks[key] = task
            self._finish_preparation(key)
            preparation_finished = True

            def forget_completed_task(completed: asyncio.Task[ScriptCallRecord]) -> None:
                if self._tasks.get(key) is completed:
                    self._tasks.pop(key, None)
                if not any(active_key[0] == call.run_id for active_key in self._tasks):
                    self._run_locks.pop(call.run_id, None)
                _release_detached_resource_ref(resource_ref, call)

            task.add_done_callback(forget_completed_task)
            return call
        finally:
            if not handed_off and resource_ref is not None:
                await run_coroutine_until_complete(resource_ref.release())
            if not preparation_finished:
                self._finish_preparation(key)

    def _finish_preparation(self, key: tuple[str, str]) -> None:
        remaining = self._preparing.get(key, 0) - 1
        if remaining > 0:
            self._preparing[key] = remaining
        else:
            self._preparing.pop(key, None)
        self._preparation_changed.set()

    def _call_is_owned(
        self,
        key: tuple[str, str],
        *,
        exclude_current_preparation: bool = False,
    ) -> bool:
        task = self._tasks.get(key)
        if task is not None and not task.done():
            return True
        preparation_count = self._preparing.get(key, 0)
        if exclude_current_preparation:
            preparation_count -= 1
        return preparation_count > 0

    def get_call(self, run_id: str, call_id: str) -> ScriptCallRecord:
        """Return one stable durable call receipt."""
        key = (run_id, call_id)
        try:
            record = self.store.get_call(run_id, call_id)
        except ScriptCallNotFoundError:
            if self._call_is_owned(key):
                msg = "Background script call acceptance is not yet determined."
                raise ScriptCallPreparationPendingError(msg) from None
            raise
        if record.state is ScriptCallState.PENDING and not self._call_is_owned(key):
            record = self.store.settle_orphaned_call(
                run_id=run_id,
                call_id=call_id,
                error=_INDETERMINATE_ERROR,
            )
        return record

    def authenticate(self, run_id: str, authorization: str | None) -> ScriptRunRecord:
        """Return the call-accepting, live-authorized run a bearer capability names, compared in constant time."""
        token_hash = script_capability_hash(_bearer_token(authorization))
        run: ScriptRunRecord | None
        try:
            run = self.store.get_run(run_id)
        except ScriptRunNotFoundError:
            run = None
        expected_hash = run.token_hash if run is not None else "0" * len(token_hash)
        matches = hmac.compare_digest(expected_hash, token_hash)
        if (
            run is not None
            and matches
            and not run.accepts_calls
            and run.run_kind == "workflow"
            and (run.execution_identity.get("channel") != "headless" or self._live_authorization(run))
        ):
            raise WorkflowAttemptRevokedError(_CALL_UNAVAILABLE)
        if (
            run is None
            or run.runtime == "monty"
            or not matches
            or not run.accepts_calls
            or not self._live_authorization(run)
        ):
            raise ScriptBrokerAuthenticationError(_CALL_UNAVAILABLE)
        return run

    def _authenticate_plain(self, run_id: str, authorization: str | None) -> ScriptRunRecord:
        """Authenticate a script or check; workflow attempts submit calls only as nodes."""
        run = self.authenticate(run_id, authorization)
        if run.run_kind == "workflow":
            raise ScriptBrokerAuthenticationError(_CALL_UNAVAILABLE)
        return run

    async def cancel_run(self, run_id: str) -> None:
        """Cancel this broker's work for a run whose capability is already revoked."""
        try:
            run = await asyncio.to_thread(self.store.get_run, run_id)
        except ScriptRunNotFoundError:
            run = None
        # Do not yield between preparation draining and cancelling the resulting execution tasks.
        while any(key[0] == run_id for key in self._preparing):
            self._preparation_changed.clear()
            await self._preparation_changed.wait()
        handoff = (
            run is not None and run.run_kind == "workflow" and run.cancellation_reason in WORKFLOW_AUTO_RESUME_REASONS
        )
        await self._cancel_active_calls(run_id, handoff=handoff)
        pending = await asyncio.to_thread(self.store.pending_calls, run_id)
        for record in pending:
            await asyncio.to_thread(
                self.store.settle_orphaned_call,
                run_id=run_id,
                call_id=record.call_id,
                error=_INDETERMINATE_ERROR,
            )
        if run is None or run.run_kind != "script_check":
            await self.runtime_resolver.settle_run_approvals(
                run_id,
                reason="Background script ownership was cancelled.",
            )

    async def _cancel_active_calls(self, run_id: str, *, handoff: bool) -> None:
        """Drain cancelled calls, retaining unfinished work if this waiter is cancelled."""
        active = [task for key, task in self._tasks.items() if key[0] == run_id and not task.done()]
        if not active:
            return
        for task in active:
            request_task_cancel(task, process_shutdown=handoff)
        try:
            # Unlike gather(), wait() lets a shutdown deadline stop waiting without cancelling its children again.
            await asyncio.wait(active)
        except asyncio.CancelledError:
            for task in active:
                if not task.done():
                    self._cleanups.retain(task)
                elif not task.cancelled():
                    task.exception()
            raise
        for task in active:
            if not task.cancelled():
                task.exception()

    async def accept_authenticated(
        self,
        request: ScriptToolCallRequest,
        authorization: str | None,
    ) -> ScriptCallRecord:
        """Authenticate and durably claim one gateway call before acknowledging it."""
        return await run_coroutine_until_complete(
            self._accept_prepared_call(request, authorization=authorization),
        )

    def workflow_shell_context(self, run_id: str, call_id: str) -> ToolExecutionContext | None:
        """Prove the built-in shell grant before a bare workflow call may reserve a worker."""
        try:
            self._require_call_admission()
            run = self.store.require_call_dispatch_allowed(run_id)
            if run.run_kind != "workflow":
                return None
            # The built-in shell has no connection to retain. The broker builds and checks it again at execution.
            return self._prepare_execution(run, _SHELL_COMMAND, f"background-script:{run_id}:{call_id}").context
        except Exception:
            # A failed proof must not reveal its candidate or worker authority.
            return None

    async def execute_for_workflow(
        self,
        run: ScriptRunRecord,
        *,
        call_id: str,
        grant: ScriptToolGrant,
        arguments: dict[str, object],
        waits: Callable[[str | None], Awaitable[object]] | None = None,
        gate_only: bool = False,
        bare: bool = False,
        placed_shell: bool = False,
    ) -> ScriptCallRecord:
        """Claim one call of the workflow attempt *run*, which its gateway authenticated, and await its receipt.

        With *gate_only* the call takes every step before its tool, the owner's live grant, the hooks and the
        operator's approval rule, and its tool is not called: a completed receipt says the call may be made.

        The stored receipt holds the tool's whole result, whatever its size, so the node can be settled from it later.
        *waits* is told `approval` when the call starts to wait for a person's decision, and None when it has one.
        The attempt's calls execute side by side: its run's engine holds them to the run's limit.
        """
        request = ScriptToolCallRequest(run.run_id, call_id, grant, arguments)
        # The call's task is created in here and keeps the context it is created in.
        token = _WORKFLOW_CALL.set(_WorkflowCall(waits, gate_only, bare, placed_shell))
        try:
            return await self._execute_trusted_call(request)
        finally:
            _WORKFLOW_CALL.reset(token)

    async def execute_for_script_check(
        self,
        run: ScriptRunRecord,
        *,
        call_id: str,
        grant: ScriptToolGrant,
        arguments: dict[str, object],
    ) -> ScriptCallRecord:
        """Broker an in-process Monty request with the same live grants and sticky denials as worker ticks."""
        if run.runtime != "monty" or not self.has_active_check_tick(run.run_id):
            raise ScriptBrokerAuthenticationError(_CALL_UNAVAILABLE)
        try:
            return await self._execute_trusted_call(ScriptToolCallRequest(run.run_id, call_id, grant, arguments))
        except (ScriptCapabilityError, ScriptBrokerAuthenticationError) as exc:
            self._mark_script_check_tool_denied(run.run_id, reason=str(exc))
            raise

    async def _execute_trusted_call(self, request: ScriptToolCallRequest) -> ScriptCallRecord:
        await run_coroutine_until_complete(
            self._accept_prepared_call(request, authorization=None, authenticated=True),
        )
        task = self._tasks.get((request.run_id, request.call_id))
        if task is None:
            return await asyncio.to_thread(self.get_call, request.run_id, request.call_id)
        # The call stays the broker's: a caller that is cancelled must not stop a tool mid-effect.
        return await asyncio.shield(task)

    async def get_authenticated(
        self,
        run_id: str,
        call_id: str,
        authorization: str | None,
    ) -> ScriptCallRecord:
        """Authenticate a receipt and settle approval debt discovered as orphaned."""
        run = await asyncio.to_thread(self._authenticate_plain, run_id, authorization)
        self._require_call_admission()
        receipt = await asyncio.to_thread(self.get_call, run_id, call_id)
        if receipt.state is ScriptCallState.INDETERMINATE and run.run_kind != "script_check":
            await self.runtime_resolver.settle_approval(
                _background_origin(run, receipt),
                reason="Background script call ownership was orphaned after restart.",
            )
        return receipt

    @contextmanager
    def check_tick(
        self,
        run_id: str,
        *,
        source: str,
        source_digest: str,
        initial_state: dict[str, object],
    ) -> Iterator[ScriptCheckTickSlot]:
        """Register an active script_check tick mailbox before process launch."""
        if run_id in self._check_ticks:
            msg = f"Script check tick slot already registered for run '{run_id}'."
            raise ValueError(msg)
        slot = ScriptCheckTickSlot(source=source, source_digest=source_digest, initial_state=initial_state)
        self._check_ticks[run_id] = slot
        try:
            yield slot
        finally:
            self._check_ticks.pop(run_id, None)

    def has_active_check_tick(self, run_id: str) -> bool:
        """Return whether an active script_check tick runner currently owns *run_id*."""
        return run_id in self._check_ticks

    def _mark_script_check_tool_denied(self, run_id: str, *, when: bool = True, reason: str | None = None) -> None:
        if not when:
            return
        slot = self._check_ticks.get(run_id)
        if slot is not None and not slot.approval_denied:
            slot.tool_denied = True
            if reason is not None and slot.denial_error is None:
                slot.denial_error = reason

    def _authenticate_script_check(self, run_id: str, authorization: str | None) -> ScriptCheckTickSlot:
        run = self.authenticate(run_id, authorization)
        if run.run_kind != "script_check":
            raise ScriptBrokerAuthenticationError(_CALL_UNAVAILABLE)
        self._require_call_admission()
        slot = self._check_ticks.get(run_id)
        if slot is None:
            raise ScriptBrokerAuthenticationError(_CALL_UNAVAILABLE)
        return slot

    async def get_authenticated_check_input(self, run_id: str, authorization: str | None) -> dict[str, object]:
        """Authenticate a script_check tick and return its snapshotted source and initial state."""
        slot = await asyncio.to_thread(self._authenticate_script_check, run_id, authorization)
        if self._check_ticks.get(run_id) is not slot:
            raise ScriptBrokerAuthenticationError(_CALL_UNAVAILABLE)
        return {"source": slot.source, "source_digest": slot.source_digest, "state": slot.initial_state}

    async def submit_authenticated_check_result(
        self,
        run_id: str,
        authorization: str | None,
        *,
        result: object,
        state: dict[str, object],
        state_changed: bool,
        error: str | None,
        error_call_id: str | None = None,
    ) -> None:
        """Authenticate a script_check tick and record its final check result idempotently."""
        slot = await asyncio.to_thread(self._authenticate_script_check, run_id, authorization)
        tool_error_code = None
        if error is not None and error_call_id is not None:
            with suppress(ScriptCallNotFoundError):
                receipt = await asyncio.to_thread(self.store.get_call, run_id, error_call_id)
                tool_error_code = script_check_receipt_error_code(receipt)
        if self._check_ticks.get(run_id) is not slot:
            raise ScriptBrokerAuthenticationError(_CALL_UNAVAILABLE)
        payload_digest = digest_arguments(
            {
                "result": result,
                "state": state,
                "state_changed": state_changed,
                "error": error,
                "error_call_id": error_call_id,
            },
        )
        if slot.submitted:
            if slot.payload_digest != payload_digest:
                msg = f"Conflicting check-result submission for run '{run_id}'."
                raise ScriptCallConflictError(msg)
            return
        slot.submitted = True
        slot.payload_digest = payload_digest
        slot.result = result
        slot.state = state
        slot.state_changed = state_changed
        slot.error = error
        slot.tool_error_code = tool_error_code
        slot.done.set()

    async def detach_runs(self, run_ids: set[str], *, timeout_seconds: float) -> None:
        """Drain primary-owned calls, retaining each worker process and its durable capability."""
        deadline = asyncio.get_running_loop().time() + max(0.0, timeout_seconds)
        tasks = tuple(task for (run_id, _call_id), task in self._tasks.items() if run_id in run_ids and not task.done())
        try:
            if tasks:
                await asyncio.wait(tasks, timeout=max(0.0, deadline - asyncio.get_running_loop().time()))
        finally:
            for task in tasks:
                if not task.done():
                    request_task_cancel(task, process_shutdown=True)
            cleanup = asyncio.create_task(self._settle_detached_runs(run_ids), name="script-detached-call-cleanup")
            self._cleanups.retain(cleanup)
        await asyncio.wait({cleanup}, timeout=max(0.0, deadline - asyncio.get_running_loop().time()))

    async def _settle_detached_runs(self, run_ids: set[str]) -> None:
        for run_id in sorted(run_ids):
            await self.cancel_run(run_id)

    async def _execute_claimed_call(
        self,
        call: ScriptCallRecord,
        request: ScriptToolCallRequest,
        *,
        resource_ref: ExecutionResourceReference | None = None,
    ) -> ScriptCallRecord:
        try:
            # Plain script calls run one at a time; workflow attempts enforce concurrency in WorkflowEngine.
            plain = _WORKFLOW_CALL.get() is None
            async with self._run_locks.setdefault(call.run_id, asyncio.Lock()) if plain else nullcontext():
                try:
                    durable_run = await asyncio.to_thread(self.store.require_call_dispatch_allowed, call.run_id)
                except ScriptCapabilityError:
                    self._mark_script_check_tool_denied(call.run_id, reason=_REVOKED_GRANT_MESSAGE)
                    return await self._publish_async(
                        call,
                        state=ScriptCallState.FAILED,
                        error=_REVOKED_GRANT_ERROR,
                    )
                return await self._execute_claimed_call_serialized(durable_run, call, request)
        finally:
            if resource_ref is not None:
                await run_coroutine_until_complete(resource_ref.release())

    async def _execute_claimed_call_serialized(  # noqa: C901, PLR0911 - exceptions map to classified receipts
        self,
        run: ScriptRunRecord,
        call: ScriptCallRecord,
        request: ScriptToolCallRequest,
    ) -> ScriptCallRecord:
        workflow_call = _WORKFLOW_CALL.get()
        bare = not call.grant.toolkit_name or (workflow_call is not None and workflow_call.bare)
        prepared: _PreparedExecution | None = None
        execution_started = False
        metadata: dict[str, object] | None = None
        try:
            execution_call = call
            if not call.grant.toolkit_name:
                function = call.grant.function_name
                owners = _launch_function_owners(run).get(function, ())
                if len(owners) != 1:
                    raise _CurrentGrantRevokedError  # noqa: TRY301 - shared durable refusal
                # Only execution is canonical; the durable claim and receipt keep the submitted spelling.
                execution_call = replace(call, grant=ScriptToolGrant(next(iter(owners)), function))
            origin = _background_origin(run, execution_call)
            workflow = run.run_kind == "workflow"
            structured_shell = request.structured_shell and not workflow and execution_call.grant == _SHELL_COMMAND
            correlation_id = f"background-script:{run.run_id}:{call.call_id}"
            prepared = await asyncio.to_thread(
                self._prepare_execution,
                run,
                execution_call.grant,
                correlation_id,
                placed_shell=bool(
                    execution_call.grant == _SHELL_COMMAND
                    and (
                        (workflow and workflow_call and workflow_call.placed_shell)
                        or (
                            run.run_kind == "script"
                            and structured_shell
                            and request.arguments.get("worker") is not None
                        )
                    ),
                ),
            )
            # The broker runs calls inline, and authored approval can happen before run_tool_call.
            read_service(prepared.function, request.arguments, allow=False)
            with agent_ai_policy_scope(prepared.context.current_config, run.agent_name):
                # A failed connect raises before the call starts; the close finishes before its receipt is published.
                async with toolkit_call_lifetime(prepared.toolkit, self._cleanups):
                    execution_started = True
                    # Workflows and the shared shell SDK use structured results.
                    structured = workflow or structured_shell
                    with structured_tool_result() if structured else nullcontext() as metadata:
                        result = await self._run_prepared_execution(
                            prepared,
                            run=run,
                            call=execution_call,
                            origin=origin,
                            arguments=request.arguments,
                        )
            if workflow:
                # The tool's effect happened and its receipt is not saved yet: where a crash test stops MindRoom.
                await hold("before_receipt")
            if not result.succeeded and not _shell_exit_completes(
                execution_call,
                result,
                metadata,
                structured=structured,
            ):
                error = self._tool_call_error(run, result, prepared.function, request.arguments, metadata)
                return await self._publish_async(call, state=ScriptCallState.FAILED, error=error, metadata=metadata)
            exit_code = (metadata or {}).get("exit_code") if structured_shell else None
            value = _strict_json_result(result.value, structured=structured, exit_code=exit_code)
            return await self._publish_async(call, state=ScriptCallState.COMPLETED, result=value, metadata=metadata)
        except asyncio.CancelledError:
            raise
        except _CurrentGrantRevokedError:
            self._mark_script_check_tool_denied(run.run_id, reason=_REVOKED_GRANT_MESSAGE)
            return await self._publish_async(call, state=ScriptCallState.FAILED, error=_REVOKED_GRANT_ERROR)
        except _InvalidToolResultError:
            return await self._publish_async(
                call,
                state=ScriptCallState.FAILED,
                error=_INVALID_RESULT_ERROR,
                metadata=metadata,
            )
        except (TypeError, ValueError) as exc:
            if bare and prepared is None:
                return await self._publish_async(call, state=ScriptCallState.FAILED, error=_REVOKED_GRANT_ERROR)
            message = sanitize_failure_text(failure_text(exc))
            authority_mismatch = isinstance(exc, _AuthorityMismatchError)
            self._mark_script_check_tool_denied(run.run_id, when=authority_mismatch, reason=message)
            return await self._publish_async(
                call,
                state=ScriptCallState.FAILED,
                error={
                    "kind": "call_rejected",
                    "message": message,
                    "retryable": False,
                },
            )
        except BaseException as exc:
            if execution_started:
                return await self._publish_async(
                    call,
                    state=ScriptCallState.INDETERMINATE,
                    error=_INDETERMINATE_ERROR,
                    metadata=metadata,
                )
            return await self._publish_async(
                call,
                state=ScriptCallState.FAILED,
                error=_REVOKED_GRANT_ERROR
                if bare and prepared is None
                else {
                    "kind": "runtime_failure",
                    "message": sanitize_failure_text(failure_text(exc)),
                    "retryable": True,
                },
            )

    def _tool_call_error(
        self,
        run: ScriptRunRecord,
        result: CallResult,
        function: ToolFunction,
        arguments: dict[str, object],
        metadata: dict[str, object] | None,
    ) -> dict[str, object]:
        script_check = run.run_kind == "script_check"
        if script_check and isinstance(result.error, ToolApprovalScriptError):
            message = sanitize_failure_text(result.failure_text)
            if (slot := self._check_ticks.get(run.run_id)) is not None:
                slot.approval_evaluation_error = message
            return {"kind": "approval_evaluation_failed", "message": message, "retryable": False}
        if script_check and result.error is not None:
            detail = (
                result.error
                if isinstance(result.error, InvalidToolArgumentsError)
                else InvalidToolArgumentsError.from_unexpected_keyword(function.parameters, arguments, result.error)
            )
            if detail is not None:
                return {
                    "kind": _INVALID_TOOL_ARGUMENTS_KIND,
                    "message": sanitize_failure_text(f"{function.name}: {detail}"),
                    "retryable": False,
                }
        refused_by = result.value.refused_by if isinstance(result.value, ToolOutcome) else None
        tool_refused = result.status in {"denied", "declined"} or refused_by is not None
        message = sanitize_failure_text(result.failure_text)
        self._mark_script_check_tool_denied(run.run_id, when=tool_refused, reason=message)
        approval_denied = result.status == "denied" and refused_by != "turn_restrictions"
        kind = (
            "approval_denied" if approval_denied else "tool_denied" if script_check and tool_refused else "tool_failure"
        )
        error: dict[str, object] = {"kind": kind, "message": message, "retryable": False}
        if metadata is not None and metadata.get("not_started") is True:
            # The call's own word that it never left for its tool: all that makes a workflow run it again.
            error["not_started"] = True
        return error

    async def _run_prepared_execution(
        self,
        prepared: _PreparedExecution,
        *,
        run: ScriptRunRecord,
        call: ScriptCallRecord,
        origin: BackgroundScriptToolOrigin,
        arguments: dict[str, object],
    ) -> CallResult:
        """Run the call through the tool-call policy; return what it came to."""
        context = prepared.context
        function = prepared.function
        tick_slot = self._check_ticks.get(run.run_id) if run.run_kind == "script_check" else None
        with tool_execution_scope(context):
            denial = check_turn_restrictions(
                context.turn_restrictions,
                function=function,
                arguments=arguments,
                runtime_context=get_tool_runtime_context(),
            )
            if denial is not None:
                return CallResult("denied", turn_restrictions_refusal(function, denial))
            if run.run_kind == "script_check":
                try:
                    _validate_script_check_tool_arguments(prepared, arguments)
                except InvalidToolArgumentsError as exc:
                    return CallResult("failed", error=exc)
            authored_decision = await _request_authored_confirmation(
                runtime_resolver=self.runtime_resolver,
                origin=origin,
                context=context,
                run=run,
                call=call,
                arguments=arguments,
                approval_config=prepared.approval_config,
                required=function.gate is ToolGate.CONFIRM,
                tick_slot=tick_slot,
            )
            approval_gate = _build_background_approval_gate(
                runtime_resolver=self.runtime_resolver,
                context=context,
                run=run,
                grant=ScriptToolGrant(call.grant.toolkit_name, function.name),
                approval_config=prepared.approval_config,
                authored_decision=authored_decision,
                execution_gate=lambda: self._current_execution_decision(prepared, run=run, call=call),
                tick_slot=tick_slot,
            )
            workflow_call = _WORKFLOW_CALL.get()
            policy = build_tool_hook_middleware(
                context.hooks,
                context.config,
                context.runtime_paths,
                origin=origin,
                approval_gate=approval_gate,
                record_activity=workflow_call is None or not workflow_call.gate_only,
            )

            def reauthorize_shell() -> None:
                durable = self.store.require_call_dispatch_allowed(run.run_id)
                self._require_current_live_execution_authority(prepared, durable, call)

            # A script run is its own run: its calls share no conversation or session state.
            call_context = ToolCallContext(
                run_id=run.run_id,
                session_id=DETACHED_SESSION_ID,
                user_id=run.owner_user_id,
                call_id=call.call_id,
                reauthorize=reauthorize_shell
                if workflow_call is not None
                and workflow_call.placed_shell
                and auxiliary_scratch_selected(context.runtime_paths)
                else None,
            )

            if workflow_call is None:
                return await run_tool_call(function, arguments, call_context, middleware=(policy,))

            async def mark_effect_started(tool_call: ToolCall, call_next: ToolNext) -> object:
                if workflow_call.gate_only:
                    # Past hooks and approval, which is all that was asked: the tool has no effect to start here.
                    return None
                # Past hooks and approval: from here a crash leaves the call's outcome unknown.
                await asyncio.to_thread(self.store.mark_call_effect_started, run.run_id, call.call_id)
                return await call_next(tool_call.arguments)

            return await run_tool_call(function, arguments, call_context, middleware=(policy, mark_effect_started))

    async def _current_execution_decision(
        self,
        prepared: _PreparedExecution,
        *,
        run: ScriptRunRecord,
        call: ScriptCallRecord,
    ) -> ToolApprovalDecision:
        """Return a fail-closed decision from durable and live authority immediately before execution."""
        try:
            durable_run = await asyncio.to_thread(self.store.require_call_dispatch_allowed, run.run_id)
            await asyncio.to_thread(self._require_current_live_execution_authority, prepared, durable_run, call)
        except ScriptRuntimeUnavailableError as exc:
            return ToolApprovalDecision(approved=False, reason=str(exc))
        except ValueError:
            return ToolApprovalDecision(
                approved=False,
                reason="Background script authority changed while approval was pending.",
            )
        return ToolApprovalDecision(approved=True)

    def _require_current_live_execution_authority(
        self,
        prepared: _PreparedExecution,
        durable_run: ScriptRunRecord,
        call: ScriptCallRecord,
    ) -> None:
        """Rebuild and validate live authority without blocking the request loop."""
        current_context = self.runtime_resolver.resolve(
            durable_run,
            correlation_id=prepared.correlation_id,
        )
        current_config = current_context.current_config
        if (
            not self._live_authorization(durable_run, config=current_config)
            or not durable_run.launch_allows(call.grant)
            or current_config != prepared.source_config
        ):
            raise _CurrentGrantRevokedError
        worker_authority = self.runtime_resolver.resolve_worker_authority(
            durable_run,
            context=current_context,
        )
        _validate_resolved_authority(durable_run, current_context, worker_authority)

    def _prepare_execution(
        self,
        run: ScriptRunRecord,
        grant: ScriptToolGrant,
        correlation_id: str,
        *,
        placed_shell: bool = False,
    ) -> _PreparedExecution:
        context = self.runtime_resolver.resolve(run, correlation_id=correlation_id)
        source_config = context.current_config
        if not self._live_authorization(run, config=source_config) or not run.launch_allows(grant):
            raise _CurrentGrantRevokedError
        with agent_ai_policy_scope(source_config, run.agent_name):
            resolved = resolve_current_script_tool(
                context,
                grant,
                run_kind=run.run_kind,
                rejected_toolkit_cleanup=self._close_rejected_toolkit,
            )
        if resolved is None:
            raise _CurrentGrantRevokedError
        worker_authority = self.runtime_resolver.resolve_worker_authority(run, context=context)
        try:
            _validate_resolved_authority(run, context, worker_authority)
        except ValueError as exc:
            raise _AuthorityMismatchError(str(exc)) from exc
        function = resolved.function
        if placed_shell:
            stand_ins = toolkit_worker_stand_ins(resolved.toolkit)
            if stand_ins is None:
                raise _CurrentGrantRevokedError
            # Authorize the original shell function, but dispatch the named placement through its private execution path.
            function = replace(function, entrypoint=stand_ins.run_placed_shell)
        return _PreparedExecution(
            context=context,
            correlation_id=correlation_id,
            source_config=source_config,
            toolkit=resolved.toolkit,
            function=function,
            approval_config=_background_approval_config(context, run),
        )

    def _close_rejected_toolkit(self, toolkit: Toolkit) -> None:
        """Finish a rejected toolkit's lifecycle from the preparation worker thread."""
        if requires_connect(toolkit):
            asyncio.run(run_toolkit_lifecycle(toolkit.close))

    async def _publish_async(
        self,
        call: ScriptCallRecord,
        *,
        state: ScriptCallState,
        result: object | None = None,
        error: object | None = None,
        metadata: dict[str, object] | None = None,
    ) -> ScriptCallRecord:
        workflow = _WORKFLOW_CALL.get()
        if error is _REVOKED_GRANT_ERROR and (not call.grant.toolkit_name or (workflow is not None and workflow.bare)):
            error = _REVOKED_GRANT_ERROR | {"message": "Tool is unavailable"}
        # Finish an entered receipt write before cancellation can scan for orphaned calls.
        return await run_blocking_until_complete(
            partial(self._publish, call, state=state, result=result, error=error, metadata=metadata),
        )

    def _publish(
        self,
        call: ScriptCallRecord,
        *,
        state: ScriptCallState,
        result: object | None,
        error: object | None,
        metadata: dict[str, object] | None,
    ) -> ScriptCallRecord:
        try:
            return self.store.publish_call_result(
                run_id=call.run_id,
                call_id=call.call_id,
                state=state,
                result=result,
                error=error,
                metadata=_json_safe_metadata(metadata),
            )
        except ScriptReceiptTooLargeError:
            return self._publish_or_indeterminate(call, state=ScriptCallState.FAILED, error=_RESULT_TOO_LARGE_ERROR)
        except BaseException:
            if state is ScriptCallState.INDETERMINATE:
                return _unstored(call)
            return self._publish_or_indeterminate(call, state=ScriptCallState.INDETERMINATE, error=_INDETERMINATE_ERROR)

    def _publish_or_indeterminate(
        self,
        call: ScriptCallRecord,
        *,
        state: ScriptCallState,
        error: object,
    ) -> ScriptCallRecord:
        try:
            return self.store.publish_call_result(run_id=call.run_id, call_id=call.call_id, state=state, error=error)
        except BaseException:
            return _unstored(call)


def _unstored(call: ScriptCallRecord) -> ScriptCallRecord:
    """Return what is known of a call whose receipt could not be stored: its tool may have been invoked."""
    started = call.effect_started_at or utc_timestamp()
    return replace(call, state=ScriptCallState.INDETERMINATE, error=_INDETERMINATE_ERROR, effect_started_at=started)


async def drain_script_tool_cleanup(
    broker: ScriptToolBroker,
    *,
    timeout_seconds: float,
) -> bool:
    """Wait boundedly for retained resource owners without cancelling them."""
    return await broker._cleanups.drain(timeout_seconds)


def _bearer_token(authorization: str | None) -> str:
    if authorization is None:
        return ""
    scheme, separator, token = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer":
        return ""
    return token.strip()


def _validate_resolved_authority(
    run: ScriptRunRecord,
    context: ToolExecutionContext,
    worker_authority: ScriptRuntimeWorkerAuthority,
) -> None:
    durable_identity = parse_tool_execution_identity_payload(
        run.execution_identity,
        error_prefix="Background script execution_identity",
    )
    live_identity = context.execution_identity
    live_config = context.current_config
    expected_process_worker_target = build_agent_toolkit_worker_target(
        "user_agent",
        context.agent_name,
        is_private=live_config.get_agent(context.agent_name).private is not None,
        execution_identity=durable_identity,
        runtime_paths=context.runtime_paths,
    )
    expected_tool_worker_target = resolve_agent_execution(
        context.agent_name,
        live_config,
        context.runtime_paths,
        execution_identity=durable_identity,
    ).worker_target
    expected_durable_worker_key = (
        None
        if run.runtime == "monty" or run.local_unsafe or expected_process_worker_target.worker_key is None
        else script_worker_key_for_run(expected_process_worker_target.worker_key, run.run_id)
    )
    if run.worker_key != expected_durable_worker_key:
        msg = "Durable script worker key does not match the requester-and-agent process scope."
        raise ValueError(msg)
    if (
        durable_identity != live_identity
        or durable_identity.agent_name != run.agent_name
        or durable_identity.requester_id != run.owner_user_id
        or durable_conversation_scope(durable_identity) != run.room_id
        or durable_identity.resolved_thread_id != run.thread_root_event_id
        or worker_authority.worker_id != run.worker_id
        or worker_authority.local_unsafe != run.local_unsafe
        or worker_authority.worker_target != expected_tool_worker_target
    ):
        msg = "Live script runtime context does not match the durable run owner."
        raise ValueError(msg)


async def _request_approval(runtime_resolver: ScriptRuntimeResolver, **request: Any) -> ToolApprovalDecision:  # noqa: ANN401
    """Ask for the requester's decision on one call, and tell the workflow call that waits for it while it does."""
    workflow_call = _WORKFLOW_CALL.get()
    waits = None if workflow_call is None else workflow_call.waits
    if waits is None or isinstance(request["context"], DetachedToolRuntime):
        return await runtime_resolver.request_approval(**request)
    await waits("approval")
    decision = await runtime_resolver.request_approval(**request)
    if decision.approved:
        await waits(None)
    return decision


def _deny_script_check_approval(tick_slot: ScriptCheckTickSlot | None, reason: str) -> ToolApprovalDecision:
    if tick_slot is not None and not tick_slot.approval_denied:
        tick_slot.approval_denied = True
        tick_slot.denial_error = reason
    return ToolApprovalDecision(approved=False, reason=reason)


def _build_background_approval_gate(
    *,
    runtime_resolver: ScriptRuntimeResolver,
    context: ToolExecutionContext,
    run: ScriptRunRecord,
    grant: ScriptToolGrant,
    approval_config: Config,
    authored_decision: ToolApprovalDecision | None,
    execution_gate: Callable[[], Awaitable[ToolApprovalDecision]],
    tick_slot: ScriptCheckTickSlot | None = None,
) -> _BackgroundApprovalGate:

    async def approval_gate(
        origin: BackgroundScriptToolOrigin,
        tool_name: str,
        arguments: dict[str, object],
    ) -> ToolApprovalDecision:
        assert tool_name == grant.function_name
        decision = authored_decision
        if decision is None:
            policy_requires_approval, timeout_seconds = await evaluate_tool_approval(
                approval_config,
                context.runtime_paths,
                grant.function_name,
                arguments,
                run.agent_name,
                toolkit_approval_alias(
                    context.config,
                    context.plugins.tools,
                    grant.toolkit_name,
                    grant.function_name,
                ),
                requester_id=origin.requester_id,
                toolkit_name=grant.toolkit_name,
            )
            if policy_requires_approval:
                if run.run_kind == "script_check":
                    reason = (
                        f"Tool '{grant.function_name}' requires approval, which is not allowed during "
                        "non-interactive script_check ticks."
                    )
                    decision = _deny_script_check_approval(tick_slot, reason)
                else:
                    decision = await _request_approval(
                        runtime_resolver,
                        origin=origin,
                        context=context,
                        grant=grant,
                        arguments=arguments,
                        timeout_seconds=timeout_seconds,
                    )
        if decision is not None and not decision.approved:
            return decision
        return await execution_gate()

    return approval_gate


async def _request_authored_confirmation(
    *,
    runtime_resolver: ScriptRuntimeResolver,
    origin: BackgroundScriptToolOrigin,
    context: ToolExecutionContext,
    run: ScriptRunRecord,
    call: ScriptCallRecord,
    arguments: dict[str, object],
    approval_config: Config,
    required: bool,
    tick_slot: ScriptCheckTickSlot | None = None,
) -> ToolApprovalDecision | None:
    """Ask for a function-authored confirmation before the call's hooks and policy approval run."""
    if not required:
        return None
    if run.run_kind == "script_check":
        reason = (
            f"Tool '{call.grant.function_name}' requires confirmation, which is not allowed during "
            "non-interactive script_check ticks."
        )
        return _deny_script_check_approval(tick_slot, reason)
    # The function asks whatever the rules say; its own rules only say how long the card stays open.
    _, timeout_seconds = await evaluate_tool_approval(
        approval_config,
        context.runtime_paths,
        call.grant.function_name,
        arguments,
        run.agent_name,
        None,
        requester_id=origin.requester_id,
        toolkit_name=call.grant.toolkit_name,
    )
    return await _request_approval(
        runtime_resolver,
        origin=origin,
        context=context,
        grant=call.grant,
        arguments=arguments,
        timeout_seconds=timeout_seconds,
    )


def _background_approval_config(
    context: ToolExecutionContext,
    run: ScriptRunRecord,
) -> Config:
    if run.run_kind != "script":
        # Workflow and script_check calls answer to the operator's live default and rules.
        return context.current_config
    return build_automation_approval_config(
        context.current_config,
        function_owners=_launch_function_owners(run),
        preapproved_toolkits=(
            frozenset(grant.toolkit_name for grant in run.grants) if run.preapprove_launch_grants else frozenset()
        ),
        never_preapprove_toolkits=NEVER_PREAPPROVE_TOOLKITS,
    )


def _launch_function_owners(run: ScriptRunRecord) -> dict[str, frozenset[str]]:
    owners: dict[str, set[str]] = {}
    for grant in run.grants:
        owners.setdefault(grant.function_name, set()).add(grant.toolkit_name)
    return {function_name: frozenset(toolkit_owners) for function_name, toolkit_owners in owners.items()}


_SHELL_COMMAND = ScriptToolGrant("shell", "run_shell_command")


def _validate_script_check_tool_arguments(prepared: _PreparedExecution, arguments: dict[str, object]) -> None:
    function = prepared.function
    entrypoint = prepared.toolkit.functions.get(function.name)
    if entrypoint is None:
        return
    signature = inspect.signature(entrypoint)
    ignored = function.compat_parameters - signature.parameters.keys()
    if function.output_file_policy is not None:
        ignored = {*ignored, OUTPUT_PATH_ARGUMENT}
    if function.offer_service:
        ignored = {*ignored, SERVICE_ARGUMENT}
    kwargs = {name: value for name, value in model_arguments(arguments, function).items() if name not in ignored}
    mark = tool_mark(entrypoint)
    if mark is not None and mark.parameters is not None:
        # A passthrough's forwarding signature can be wider than its declared contract.
        validate_tool_arguments(mark.parameters, kwargs)
        try:
            signature.bind(**kwargs)
        except TypeError:
            raise InvalidToolArgumentsError from None
        return
    # Match validate_call's native coercions without invoking the tool or changing what approval sees.
    schema = generate_arguments_schema(
        entrypoint,
        schema_type="arguments",
        config=ConfigDict(arbitrary_types_allowed=True),
    )
    try:
        SchemaValidator(schema).validate_python(ArgsKwargs((), kwargs))
    except ValidationError as exc:
        detail = InvalidToolArgumentsError.from_unexpected_keyword(function.parameters, kwargs, exc)
        raise (detail or InvalidToolArgumentsError()) from None


def _shell_exit_completes(
    call: ScriptCallRecord,
    result: CallResult,
    metadata: dict[str, object] | None,
    *,
    structured: bool,
) -> bool:
    """Return whether a failed shell outcome settles as COMPLETED, requiring an exit code for structured calls."""
    value = result.value
    if call.grant != _SHELL_COMMAND or not isinstance(value, ToolOutcome) or value.counts_as_tool_failure:
        return False
    code = (metadata or {}).get("exit_code")
    return not structured or type(code) is int


def _strict_json_result(result: object, *, structured: bool, exit_code: object = None) -> object:
    normalized = to_json_compatible(client_tool_result(result, structured=structured))
    if type(exit_code) is int:
        normalized = {"output": normalized, "exit_code": exit_code}
    try:
        json.dumps(
            normalized,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise _InvalidToolResultError from exc
    return normalized


def _json_safe_metadata(metadata: dict[str, object] | None) -> dict[str, object] | None:
    """Validate each fact with the store's JSON encoding so one bad fact cannot lose the receipt."""
    safe: dict[str, object] = {}
    for key, value in (metadata or {}).items():
        with suppress(TypeError, ValueError, RecursionError):
            json.dumps({key: value}, allow_nan=False)
            safe[key] = value
    return safe or None


def _acquire_response_resource_ref() -> ExecutionResourceReference | None:
    resources = current_response_resources()
    if resources is None:
        return None
    try:
        return resources.acquire()
    except RuntimeError as exc:
        raise ScriptRuntimeUnavailableError(str(exc)) from exc


def _release_detached_resource_ref(
    resource_ref: ExecutionResourceReference | None,
    call: ScriptCallRecord,
) -> None:
    if resource_ref is not None and not resource_ref.released:
        create_background_task(
            resource_ref.release(),
            name=f"script-tool-resource-release:{call.run_id}:{call.call_id}",
        )
