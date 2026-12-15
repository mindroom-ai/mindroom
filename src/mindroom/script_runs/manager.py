"""Primary-owned lifecycle management for background Python scripts."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import sys
import uuid
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable
from weakref import WeakValueDictionary

from mindroom.agent_cli_launchers import local_agent_cli_bin_dir
from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.cancellation import task_is_process_shutdown
from mindroom.config.resolution import agent_policy
from mindroom.config.tool_aliases import TOOL_ALIASES
from mindroom.constants import subprocess_path_with_prepends
from mindroom.failure_text import failure_text
from mindroom.logging_config import get_logger
from mindroom.origins import configured_public_url
from mindroom.path_confinement import (
    open_directory_within_root,
    read_regular_file_within_root,
    resolve_path_within_root,
    write_file_within_root,
)
from mindroom.runtime_env_policy import scrub_active_service_venv_env
from mindroom.script_runs import launch_contract
from mindroom.script_runs.models import (
    TERMINAL_SCRIPT_RUN_STATES,
    ScriptRunRecord,
    ScriptRunState,
    ScriptToolGrant,
    script_run_kind,
    script_worker_key_belongs_to_run,
    script_worker_key_for_run,
    validated_script_run_id,
)
from mindroom.script_runs.policy import resolve_script_launch_grants, resolve_script_launch_toolkit_names
from mindroom.script_runs.reasons import (
    AMBIGUOUS_LAUNCH,
    INTERRUPTION_REASONS,
    MAX_RUNTIME_EXCEEDED,
    OWNER_CANCELLATION,
    PROCESS_EXIT_OBSERVED,
    RUNTIME_SHUTDOWN,
    SUPERVISOR_UNAVAILABLE,
)
from mindroom.script_runs.recovery import script_recovery_signature
from mindroom.script_runs.store import (
    MAX_RUN_ERROR_BYTES,
    MAX_RUN_OUTPUT_BYTES,
    ScriptRunNotFoundError,
    ScriptRunStore,
    mint_script_capability,
)
from mindroom.script_runs.supervised import (
    ScriptSnapshot,
    launch_supervised_script,
    local_script_namespace,
    signal_supervised_script,
    supervised_script_status,
)
from mindroom.script_runs.wire import ScriptWorkerError, WorkerScriptCancel, WorkerScriptStatus
from mindroom.shell.supervisor import (
    ShellSupervisorStartupError,
    background_script_supervision_supported,
    ensure_shell_supervisor,
)
from mindroom.tool_system.placement import sandbox_proxy_config
from mindroom.tool_system.sandbox_proxy import runner_config_snapshot
from mindroom.tool_system.worker_routing import (
    build_agent_toolkit_worker_target,
    durable_conversation_scope,
    serialize_tool_execution_identity,
)
from mindroom.workers.backend import (
    RetiringWorkerBackend,
    WorkerAllocationUncertainError,
    WorkerBackendError,
    worker_readiness_cancellation,
)
from mindroom.workers.backend_kinds import WorkerBackendKind, worker_backend_kind
from mindroom.workers.backends.static_runner import StaticSandboxRunnerBackend
from mindroom.workers.models import ScriptResourceProfileName, ScriptResourceProfiles, WorkerHandle, WorkerSpec
from mindroom.workers.runtime import current_worker_launch_config
from mindroom.workers.worker_retirement import remove_directory_tree_at

if TYPE_CHECKING:
    import builtins
    from collections.abc import Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.script_runs.models import RunKind
    from mindroom.script_runs.worker_client import ScriptWorkerClient
    from mindroom.tool_system.runtime_context import ToolExecutionContext
    from mindroom.workers.backend import WorkerBackend

__all__ = [
    "ScriptRunLimits",
    "ScriptRunManager",
    "ScriptRunManagerError",
    "ScriptRunStatus",
    "ScriptRuntimeNotReadyError",
    "script_execution_uses_worker",
    "script_gateway_isolated",
    "unsupported_private_script_worker_scope_message",
    "unsupported_script_worker_backend_message",
    "workflow_placement",
]

logger = get_logger(__name__)

_LOCAL_EXECUTION_MODES = frozenset({"off", "local", "disabled"})
_WORKER_EXECUTION_MODES = frozenset({"all", "sandbox_all", "selective", "sandbox_selective"})
# One attempt's process limit. The run's working time is the workflow engine's to enforce.
_WORKFLOW_ATTEMPT_SECONDS = 30 * 24 * 3600
_WORKFLOW_PLACEMENT_REFUSAL = (
    "Workflows run code. Route this agent to a worker, "
    "or set defaults.allow_shell_without_worker: true to run it on this machine."
)
_STATIC_RUNNER_SCRIPT_ERROR = (
    "Background scripts cannot use the shared static sandbox runner; configure explicit "
    "unsafe-local mode or a dedicated Docker or isolated Kubernetes worker backend."
)
_KUBERNETES_GATEWAY_SCRIPT_ERROR = (
    "Kubernetes background scripts require a gateway-only listener; "
    "use Docker or explicit unsafe-local mode until that boundary is configured."
)
_MISSING_SCRIPT_GATEWAY_URL_ERROR = (
    "Background-script workers require MINDROOM_SCRIPT_GATEWAY_URL or MINDROOM_PUBLIC_URL."
)


class ScriptRunManagerError(ValueError):
    """Raised when a background script lifecycle request cannot be fulfilled."""


class ScriptRuntimeNotReadyError(ScriptRunManagerError):
    """Raised for a launch while the script runtime still cleans up what an earlier primary left."""


# What a start, status, or cancel request reports as its own error: the worker or supervisor refused or was unreachable.
_REQUEST_FAILURES = (ScriptWorkerError, ShellSupervisorStartupError, WorkerBackendError)


class _AmbiguousLaunchError(Exception):
    """Carry the original launch error past generic pre-spawn failure handling."""

    def __init__(self, cause: BaseException) -> None:
        self.cause = cause
        super().__init__(str(cause))


class _ScriptBroker(Protocol):
    async def cancel_run(self, run_id: str) -> None:
        """Cancel in-process broker executions for one revoked run."""


@runtime_checkable
class _ScriptResourceProfileBackend(Protocol):
    def script_resource_profiles(self) -> ScriptResourceProfiles:
        """Return the bounded resource profiles this backend can enforce."""


def script_execution_uses_worker(
    runtime_paths: RuntimePaths,
    *,
    worker_backend_configured: bool,
) -> bool:
    """Return whether configured script execution leaves the primary process."""
    proxy_config = sandbox_proxy_config(runtime_paths)
    if proxy_config.execution_mode in _LOCAL_EXECUTION_MODES:
        return False
    if proxy_config.execution_mode in _WORKER_EXECUTION_MODES:
        return True
    return proxy_config.execution_mode is None and (worker_backend_configured or proxy_config.proxy_url is not None)


def workflow_placement(config: Config, runtime_paths: RuntimePaths) -> str:
    """Return where a workflow attempt runs, `worker` or `local`, or the sentence that refuses it.

    Returns `"worker"`, `"local"`, or a refusal message string explaining why placement is unavailable.
    A configured dedicated backend or sandbox proxy always wins, so a backend that is down fails the launch
    instead of moving the script to the host.
    """
    try:
        dedicated_backend = worker_backend_kind(runtime_paths).dedicated
    except WorkerBackendError as exc:
        return str(exc)
    if script_execution_uses_worker(
        runtime_paths,
        worker_backend_configured=dedicated_backend,
    ):
        return "worker"
    local_allowed = (
        config.defaults.allow_shell_without_worker
        or sandbox_proxy_config(runtime_paths).execution_mode in _LOCAL_EXECUTION_MODES
    )
    if not local_allowed:
        return _WORKFLOW_PLACEMENT_REFUSAL
    if not background_script_supervision_supported():
        return "Local workflow execution requires Linux process-group containment; configure a dedicated worker."
    return "local"


def script_gateway_isolated(runtime_paths: RuntimePaths) -> bool:
    """Return whether workers reach the primary only through an explicit gateway-only listener."""
    return runtime_paths.env_flag("MINDROOM_SCRIPT_GATEWAY_ISOLATED") and bool(
        (runtime_paths.env_value("MINDROOM_SCRIPT_GATEWAY_URL") or "").strip(),
    )


@dataclass(frozen=True, slots=True)
class ScriptRunLimits:
    """Per-tool limits captured durably when a script starts."""

    allowed_tools: tuple[str, ...] | None = None
    max_concurrent_runs: int = 3
    max_tool_calls_per_minute: int = 30
    max_runtime_hours: float = 24

    def __post_init__(self) -> None:
        """Reject limits that cannot be enforced safely and predictably."""
        if (
            isinstance(self.max_concurrent_runs, bool)
            or not isinstance(self.max_concurrent_runs, int)
            or isinstance(self.max_tool_calls_per_minute, bool)
            or not isinstance(self.max_tool_calls_per_minute, int)
            or self.max_concurrent_runs <= 0
            or self.max_tool_calls_per_minute <= 0
        ):
            msg = "Background script limits must be positive."
            raise ScriptRunManagerError(msg)
        if (
            isinstance(self.max_runtime_hours, bool)
            or not isinstance(self.max_runtime_hours, int | float)
            or not math.isfinite(self.max_runtime_hours)
            or self.max_runtime_hours <= 0
        ):
            msg = "Background script runtime limit must be positive and finite."
            raise ScriptRunManagerError(msg)
        if self.allowed_tools is not None and any(not name.strip() for name in self.allowed_tools):
            msg = "Background script allowed tools must contain non-empty names."
            raise ScriptRunManagerError(msg)


@dataclass(frozen=True, slots=True)
class ScriptRunStatus:
    """One durable run record paired with its latest supervisor output."""

    run: ScriptRunRecord
    output: str = ""


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(slots=True)
class ScriptRunManager:
    """Own durable script intent while existing supervisors own process signals."""

    store: ScriptRunStore
    broker: _ScriptBroker
    worker_client: ScriptWorkerClient
    worker_backend: WorkerBackend | None
    gateway_url: str
    grant_resolver: Callable[[ToolExecutionContext], tuple[ScriptToolGrant, ...]] = resolve_script_launch_grants
    toolkit_name_resolver: Callable[[ToolExecutionContext], frozenset[str]] = resolve_script_launch_toolkit_names
    cancellation_grace_seconds: float = 2.0
    cancellation_poll_interval_seconds: float = 0.05
    # The current time, which each run's maximum runtime is measured against.
    clock: Callable[[], datetime] = _utc_now
    _launch_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _run_locks: WeakValueDictionary[str, asyncio.Lock] = field(
        default_factory=WeakValueDictionary,
        init=False,
        repr=False,
    )
    _launch_admission_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _launches_drained: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _launches_in_progress: int = field(default=0, init=False)
    _launch_admission_closed: bool = field(default=False, init=False)
    _startup_reconciliation_owners: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        """Mark the empty admission set as drained before any launch begins."""
        self._launches_drained.set()

    def resource_profiles(self) -> dict[str, object]:
        """Return the exact bounded profiles available for this runtime."""
        backend = self.worker_backend
        if not isinstance(backend, _ScriptResourceProfileBackend):
            return {"default_profile": None, "profiles": {}}
        return asdict(backend.script_resource_profiles())

    async def begin_shutdown(self) -> None:
        """Permanently reject new launches and drain every already-admitted launch."""
        async with self._launch_admission_lock:
            self._launch_admission_closed = True
            if self._launches_in_progress == 0:
                self._launches_drained.set()
        await self._launches_drained.wait()

    def _launch_cleanup_handed_off(self, run: ScriptRunRecord, launch: asyncio.Task[object] | None) -> bool:
        """Script runtime shutdown owns admitted launches once fenced, or when their workflow or tick hands them off."""
        return self._launch_admission_closed or (run.run_kind != "script" and task_is_process_shutdown(launch))

    async def begin_startup_reconciliation(self) -> None:
        """Acquire a launch fence and drain admitted launches, undoing acquisition on failure."""
        async with self._launch_admission_lock:
            self._startup_reconciliation_owners += 1
            if self._launches_in_progress == 0:
                self._launches_drained.set()
        try:
            await self._launches_drained.wait()
        except BaseException:
            # Cancellation before acquiring the lock above never owns a fence to release.
            await run_coroutine_until_complete(self.end_startup_reconciliation())
            raise

    async def end_startup_reconciliation(self) -> None:
        """Reopen launch admission only after startup cleanup is durably complete."""
        async with self._launch_admission_lock:
            if self._startup_reconciliation_owners <= 0:
                msg = "Background script runtime reconciliation is not active."
                raise ScriptRunManagerError(msg)
            self._startup_reconciliation_owners -= 1

    async def _admit_launch(self) -> None:
        async with self._launch_admission_lock:
            if self._launch_admission_closed:
                msg = "Background script runtime is shutting down."
                raise ScriptRunManagerError(msg)
            if self._startup_reconciliation_owners:
                msg = "Background script runtime reconciliation is in progress."
                raise ScriptRuntimeNotReadyError(msg)
            self._launches_in_progress += 1
            self._launches_drained.clear()

    async def _release_launch_admission(self) -> None:
        async with self._launch_admission_lock:
            self._launches_in_progress -= 1
            if self._launches_in_progress == 0:
                self._launches_drained.set()

    async def _resolve_launch_grants(
        self,
        context: ToolExecutionContext,
        limits: ScriptRunLimits,
    ) -> tuple[ScriptToolGrant, ...]:
        """Resolve one launch snapshot and apply its authored toolkit allowlist."""
        launch_grants = await asyncio.to_thread(self.grant_resolver, context)
        if limits.allowed_tools is None:
            return launch_grants
        allowed_tools = frozenset(limits.allowed_tools)
        eligible_toolkits = await asyncio.to_thread(self.toolkit_name_resolver, context)
        unknown_toolkits = allowed_tools - eligible_toolkits
        if unknown_toolkits:
            names = ", ".join(sorted(unknown_toolkits))
            msg = f"Background script allowed_tools contains unknown or ineligible toolkit names: {names}."
            if aliased := sorted(unknown_toolkits & TOOL_ALIASES.keys()):
                replacements = ", ".join(f"name {TOOL_ALIASES[alias]} instead of {alias}" for alias in aliased)
                msg += f" Renamed toolkits require their canonical names in allowed_tools: {replacements}."
            raise ScriptRunManagerError(msg)
        return tuple(grant for grant in launch_grants if grant.toolkit_name in allowed_tools)

    def _launches_on_worker(self, context: ToolExecutionContext, *, workflow: bool) -> bool:
        """Return whether the launch leaves the primary, raising the refusal of a workflow that may run nowhere."""
        if not workflow:
            return script_execution_uses_worker(
                context.runtime_paths,
                worker_backend_configured=self.worker_backend is not None,
            )
        placement = workflow_placement(context.config, context.runtime_paths)
        if placement not in {"worker", "local"}:
            raise ScriptRunManagerError(placement)
        return placement == "worker"

    def _validate_worker_launch_before_admission(self, context: ToolExecutionContext, *, managed_run: bool) -> None:
        """Check worker launch prerequisites before resolving standalone grants."""
        _require_supported_private_script_worker_scope(context)
        if not self.gateway_url:
            raise ScriptRunManagerError(_MISSING_SCRIPT_GATEWAY_URL_ERROR)
        # Managed runs must see the retryable startup fence before checking the backend.
        if not managed_run:
            _require_script_launch_backend(self.worker_backend, context.runtime_paths)

    async def run(
        self,
        context: ToolExecutionContext,
        *,
        source: str | None = None,
        path: str | None = None,
        name: str | None = None,
        resource_profile: ScriptResourceProfileName | None = None,
        limits: ScriptRunLimits | None = None,
        workflow_run_id: str | None = None,
        fresh_attempt: bool = False,
        run_id: str | None = None,
        script_check_rule_uid: str | None = None,
        max_runtime_seconds: int | None = None,
    ) -> ScriptRunRecord:
        """Snapshot and launch one Python source under its resolved execution scope.

        With *workflow_run_id* or *script_check_rule_uid*, placement follows workflow_placement, launch grants stay
        empty (live tools are checked per call), and the run is hidden from plain-script listings and limits.
        A workflow's *fresh_attempt* opts into a shorter initial gateway handshake.
        """
        try:
            run_kind = script_run_kind(workflow_run_id, script_check_rule_uid)
        except ValueError as exc:
            raise ScriptRunManagerError(str(exc)) from exc
        resolved_run_id, resolved_max_runtime = _validate_run_options(
            run_kind=run_kind,
            run_id=run_id,
            max_runtime_seconds=max_runtime_seconds,
            effective_limits=(effective_limits := limits or ScriptRunLimits()),
        )
        managed_run = run_kind != "script"
        source_bytes = await self.resolve_source(context, source=source, path=path)
        source_digest = hashlib.sha256(source_bytes).hexdigest()
        execution_identity = context.execution_identity
        worker_target = build_agent_toolkit_worker_target(
            "user_agent",
            context.agent_name,
            is_private=context.config.get_agent(context.agent_name).private is not None,
            execution_identity=execution_identity,
            runtime_paths=context.runtime_paths,
        )
        execution_mode = sandbox_proxy_config(context.runtime_paths).execution_mode
        worker_spec: WorkerSpec | None
        if self._launches_on_worker(context, workflow=managed_run):
            self._validate_worker_launch_before_admission(context, managed_run=managed_run)
            if worker_target.worker_key is None:
                msg = "Background script worker scope could not be resolved for this requester."
                raise ScriptRunManagerError(msg)
            worker_spec = WorkerSpec(
                worker_key=script_worker_key_for_run(worker_target.worker_key, resolved_run_id),
                private_agent_names=worker_target.private_agent_names,
                mirror_grantable_credentials=False,
                state_scope_worker_key=worker_target.worker_key,
                wait_for_setup=False,
            )
        elif managed_run or execution_mode in _LOCAL_EXECUTION_MODES:
            if resource_profile is not None:
                msg = "Resource profiles require a worker backend that advertises enforceable profiles."
                raise ScriptRunManagerError(msg)
            if not background_script_supervision_supported():
                msg = "Background scripts require Linux or macOS process supervision."
                raise ScriptRunManagerError(msg)
            worker_spec = None
        else:
            msg = "Background scripts require a worker or an explicitly disabled sandbox."
            raise ScriptRunManagerError(msg)

        # Workflow attempts and script_check ticks resolve live tools per call instead of capturing launch grants.
        launch_grants = () if managed_run else await self._resolve_launch_grants(context, effective_limits)
        token, token_hash = mint_script_capability()
        run = ScriptRunRecord(
            run_id=resolved_run_id,
            agent_name=context.agent_name,
            owner_user_id=context.requester_id,
            room_id=durable_conversation_scope(execution_identity),
            thread_root_event_id=execution_identity.resolved_thread_id,
            execution_identity=serialize_tool_execution_identity(execution_identity),
            source_digest=source_digest,
            grants=launch_grants,
            token_hash=token_hash,
            preapprove_launch_grants=(not managed_run) and effective_limits.allowed_tools is not None,
            worker_key=None if worker_spec is None else worker_spec.worker_key,
            worker_backend_locator=None,
            workflow_run_id=workflow_run_id,
            script_check_rule_uid=script_check_rule_uid,
            name=_validated_name(name),
            local_unsafe=worker_spec is None,
            max_tool_calls_per_minute=effective_limits.max_tool_calls_per_minute,
            max_runtime_seconds=resolved_max_runtime,
            turn_restrictions=context.turn_restrictions.derived(),
        )
        await self._admit_launch()
        try:
            if worker_spec is not None:
                run, worker_spec = await self._bind_admitted_worker_profile(
                    context,
                    run=run,
                    worker_spec=worker_spec,
                    requested_profile=resource_profile,
                )
            return await self._create_and_launch(
                context,
                run=run,
                source=source_bytes,
                token=token,
                fresh_attempt=fresh_attempt and run_kind == "workflow",
                max_concurrent_runs=effective_limits.max_concurrent_runs,
                worker_spec=worker_spec,
            )
        except _REQUEST_FAILURES as exc:
            raise ScriptRunManagerError(str(exc)) from exc
        finally:
            await self._release_launch_admission()

    async def _bind_admitted_worker_profile(
        self,
        context: ToolExecutionContext,
        *,
        run: ScriptRunRecord,
        worker_spec: WorkerSpec,
        requested_profile: ScriptResourceProfileName | None,
    ) -> tuple[ScriptRunRecord, WorkerSpec]:
        """Bind persisted quantities to the same refreshed backend that creates the worker.

        Read once admitted, the launch names the authority the worker launches with: a reload that changes it waits
        for admitted launches and fences new ones until it is published, and any other reload leaves it unchanged.
        """
        backend = _require_script_launch_backend(self.worker_backend, context.runtime_paths)
        # Deriving the launch can build the tool validation snapshot, so it stays off the event loop.
        launch = await asyncio.to_thread(current_worker_launch_config, context.runtime_paths)
        profile, requests, limits = _resolve_script_resource_profile(backend, requested_profile)
        return (
            replace(
                run,
                worker_backend_locator=backend.cleanup_locator,
                # A workflow attempt stores none: a new primary retires its process and the engine starts the next.
                recovery_signature=None
                if run.run_kind != "script"
                else script_recovery_signature(
                    backend=self.worker_backend,
                    # The config the worker launches with, so recovery binds to the authority it actually got.
                    config=launch.config,
                    agent_name=context.agent_name,
                    gateway_url=self.gateway_url,
                    resource_profile=profile,
                ),
                resource_profile=profile,
                resource_requests=requests,
                resource_limits=limits,
            ),
            replace(worker_spec, resource_profile=profile),
        )

    async def _create_and_launch(
        self,
        context: ToolExecutionContext,
        *,
        run: ScriptRunRecord,
        source: bytes,
        token: str,
        fresh_attempt: bool,
        max_concurrent_runs: int,
        worker_spec: WorkerSpec | None,
    ) -> ScriptRunRecord:
        run_lock = self._run_lock(run.run_id)
        async with run_lock:
            try:
                async with self._launch_lock:
                    active = await asyncio.to_thread(
                        self.store.list_runs,
                        agent_name=context.agent_name,
                        owner_user_id=context.requester_id,
                        include_finished=False,
                    )
                    # The limit is the plain scripts': the workflow store limits its owner's top-level runs, and
                    # the attempt of a run inside another takes no slot.
                    plain = sum(active_run.run_kind == "script" for active_run in active)
                    if run.run_kind == "script" and plain >= max_concurrent_runs:
                        _raise_concurrent_run_limit()
                    await run_blocking_until_complete(self.store.create_run, run)
                created = await asyncio.to_thread(self.store.get_run, run.run_id)
                if created.cancel_requested_at is not None:
                    return await self._complete_cancel_before_spawn(created)
                if worker_spec is None:
                    return await self._launch_local(
                        context,
                        run=run,
                        source=source,
                        token=token,
                        fresh_attempt=fresh_attempt,
                    )
                return await self._launch_worker(
                    context,
                    run=run,
                    source=source,
                    token=token,
                    fresh_attempt=fresh_attempt,
                    worker_spec=worker_spec,
                )
            except _AmbiguousLaunchError as exc:
                raise exc.cause from None
            except BaseException as exc:
                handed_off = self._launch_cleanup_handed_off(run, asyncio.current_task())
                ambiguous = isinstance(exc, WorkerAllocationUncertainError) or isinstance(
                    exc.__cause__,
                    WorkerAllocationUncertainError,
                )
                if handed_off or ambiguous:
                    # Keep the durable worker key until reconciliation has checked the allocation and cleaned it up.
                    with suppress(ScriptRunNotFoundError):
                        await run_coroutine_until_complete(
                            asyncio.to_thread(
                                self.request_revocation,
                                run.run_id,
                                reason=RUNTIME_SHUTDOWN if handed_off else AMBIGUOUS_LAUNCH,
                            ),
                        )
                else:
                    await run_coroutine_until_complete(self._finalize_failed_launch(run, exc))
                raise

    async def _finalize_failed_launch(self, run: ScriptRunRecord, failure: BaseException) -> None:
        try:
            durable = await asyncio.to_thread(self.store.get_run, run.run_id)
        except ScriptRunNotFoundError:
            return
        if durable.state in TERMINAL_SCRIPT_RUN_STATES:
            return
        error = _bounded_error(failure)
        if durable.cancel_requested_at is not None:
            failure_state = _terminal_state_for(durable)
        else:
            failure_state = (
                ScriptRunState.INTERRUPTED if isinstance(failure, asyncio.CancelledError) else ScriptRunState.FAILED
            )
            durable = await asyncio.to_thread(self.store.request_cancel, run.run_id, reason=error)
        await self._release_and_finalize(durable, state=failure_state, error=error)

    async def _complete_cancel_before_spawn(
        self,
        run: ScriptRunRecord,
    ) -> ScriptRunRecord:
        if run.state in TERMINAL_SCRIPT_RUN_STATES:
            return run
        return await self._release_and_finalize(run, state=_terminal_state_for(run))

    async def _release_and_finalize(
        self,
        run: ScriptRunRecord,
        *,
        state: ScriptRunState,
        error: str | None = None,
        broker_revoked: bool = False,
    ) -> ScriptRunRecord:
        """Release broker and owned resources before publishing one terminal state."""
        if not broker_revoked:
            await self.broker.cancel_run(run.run_id)
        await self._cleanup_owned_resources(run)
        return await asyncio.to_thread(self.store.finalize_cleaned_run, run.run_id, state=state, error=error)

    async def status(
        self,
        context: ToolExecutionContext,
        *,
        run_id: str,
    ) -> ScriptRunStatus:
        """Return one owned run after reconciling its supervisor state."""
        try:
            async with self._run_lock(run_id):
                run = await self._owned_run(context, run_id)
                return await self._status_locked(context, run)
        except _REQUEST_FAILURES as exc:
            raise ScriptRunManagerError(str(exc)) from exc

    async def _status_locked(
        self,
        context: ToolExecutionContext,
        run: ScriptRunRecord,
    ) -> ScriptRunStatus:
        """Return status while launch allocation and cleanup are excluded."""
        if run.state in TERMINAL_SCRIPT_RUN_STATES:
            return ScriptRunStatus(run=run, output=run.output)
        if run.cancel_requested_at is not None:
            try:
                reconciled = await self._terminate_durable_run_locked(
                    run.run_id,
                    reason=run.cancellation_reason or OWNER_CANCELLATION,
                )
            except (ScriptRunManagerError, *_REQUEST_FAILURES):
                pending = await self._owned_run(context, run.run_id)
                if pending.finished_at is not None:
                    return ScriptRunStatus(run=pending, output=pending.output)
                status = await self._process_status(pending)
                return ScriptRunStatus(run=pending, output=status.output)
            return ScriptRunStatus(run=reconciled, output=reconciled.output)
        if _runtime_expired(run, now=self.clock()):
            reconciled = await self._terminate_durable_run_locked(run.run_id, reason=MAX_RUNTIME_EXCEEDED)
            return ScriptRunStatus(run=reconciled, output=reconciled.output)
        status = await self._process_status(run)
        reconciled = await self._apply_process_status(run, status)
        return ScriptRunStatus(
            run=reconciled,
            output=reconciled.output if reconciled.state in TERMINAL_SCRIPT_RUN_STATES else status.output,
        )

    async def cancel(
        self,
        context: ToolExecutionContext,
        *,
        run_id: str,
        force: bool = False,
    ) -> ScriptRunRecord:
        """Revoke one run durably, then signal its process and publish the confirmed terminal outcome."""
        try:
            run = await self._owned_run(context, run_id)
            if run.state not in TERMINAL_SCRIPT_RUN_STATES:
                await asyncio.to_thread(self.store.request_cancel, run_id, reason=OWNER_CANCELLATION)
            async with self._run_lock(run_id):
                return await self._terminate_durable_run_locked(run_id, force=force, reason=OWNER_CANCELLATION)
        except _REQUEST_FAILURES as exc:
            raise ScriptRunManagerError(str(exc)) from exc

    async def revoke(self, run_id: str, *, reason: str) -> ScriptRunRecord:
        """Persist lifecycle revocation and cancel broker ownership without a live bot."""
        revoked = await asyncio.to_thread(self.request_revocation, run_id, reason=reason)
        await self.broker.cancel_run(run_id)
        return revoked

    def request_revocation(self, run_id: str, *, reason: str) -> ScriptRunRecord:
        """Persist lifecycle desired state before any broker or supervisor work."""
        return self.store.request_cancel(run_id, reason=reason)

    async def _terminate_durable_run_locked(
        self,
        run_id: str,
        *,
        force: bool = False,
        reason: str,
        broker_revoked: bool = False,
    ) -> ScriptRunRecord:
        run = await asyncio.to_thread(self.store.get_run, run_id)
        if run.state in TERMINAL_SCRIPT_RUN_STATES:
            return run
        if run.finished_at is not None:
            return await self._finalize_observed_exit(run, broker_revoked=broker_revoked)
        revoked = await asyncio.to_thread(self.store.request_cancel, run_id, reason=reason)
        broker_error: BaseException | None = None
        if not broker_revoked:
            try:
                await self.broker.cancel_run(run_id)
            except BaseException as exc:
                broker_error = exc
        revoked = await self._reconcile_revoked_process_run(revoked, force=force)
        if broker_error is not None:
            raise broker_error
        return await self._finalize_observed_exit(revoked, broker_revoked=True)

    async def list(
        self,
        context: ToolExecutionContext,
        *,
        include_finished: bool = True,
    ) -> builtins.list[ScriptRunRecord]:
        """List only the plain scripts owned by the current requester and agent; a workflow's attempts are its run's."""
        runs = await asyncio.to_thread(
            self.store.list_runs,
            agent_name=context.agent_name,
            owner_user_id=context.requester_id,
            include_finished=include_finished,
        )
        return [run for run in runs if run.run_kind == "script"]

    def is_run_busy(self, run_id: str) -> bool:
        """Return whether an in-process operation currently holds the run lock."""
        lock = self._run_locks.get(run_id)
        return lock is not None and lock.locked()

    async def reconcile_durable(
        self,
        *,
        run_id: str,
        broker_revoked: bool = False,
    ) -> ScriptRunRecord:
        """Reconcile process truth for one trusted durable lifecycle record."""
        try:
            async with self._run_lock(run_id):
                run = await asyncio.to_thread(self.store.get_run, run_id)
                if run.state in TERMINAL_SCRIPT_RUN_STATES:
                    return run
                # An observed exit is always revoked too, and termination finalizes it without signalling again.
                if run.cancel_requested_at is not None:
                    return await self._terminate_durable_run_locked(
                        run_id,
                        reason=run.cancellation_reason or OWNER_CANCELLATION,
                        broker_revoked=broker_revoked,
                    )
                if _runtime_expired(run, now=self.clock()):
                    return await self._terminate_durable_run_locked(run_id, reason=MAX_RUNTIME_EXCEEDED)
                status = await self._process_status(run)
                return await self._apply_process_status(run, status)
        except _REQUEST_FAILURES as exc:
            raise ScriptRunManagerError(str(exc)) from exc

    async def observe_process_exit(self, run_id: str) -> ScriptRunRecord | None:
        """Query process status and durably record exit without waiting for worker retirement."""
        try:
            # Read durable state first so a concurrent reconcile_durable holding the run lock
            # through slow worker retirement cannot block observing an already-recorded exit.
            try:
                existing = await asyncio.to_thread(self.store.get_run, run_id)
            except ScriptRunNotFoundError:
                return None
            if existing.state in TERMINAL_SCRIPT_RUN_STATES or existing.finished_at is not None:
                return existing
            async with self._run_lock(run_id):
                try:
                    run = await asyncio.to_thread(self.store.get_run, run_id)
                except ScriptRunNotFoundError:
                    return None
                if run.state in TERMINAL_SCRIPT_RUN_STATES or run.finished_at is not None:
                    return run
                status = await self._process_status(run)
                if status.state == "running":
                    return None
                return await self._record_observed_process_exit(run, status)
        except _REQUEST_FAILURES as exc:
            raise ScriptRunManagerError(str(exc)) from exc

    async def reconcile_revoked_process(self, *, run_id: str) -> ScriptRunRecord:
        """Record process truth for one already-revoked run without broker or resource cleanup."""
        async with self._run_lock(run_id):
            run = await asyncio.to_thread(self.store.get_run, run_id)
            if run.state in TERMINAL_SCRIPT_RUN_STATES or run.finished_at is not None:
                return run
            if run.cancel_requested_at is None:
                msg = "Background script process-only reconciliation requires durable revocation."
                raise ScriptRunManagerError(msg)
            return await self._reconcile_revoked_process_run(run, force=False)

    async def _launch_worker(
        self,
        context: ToolExecutionContext,
        *,
        run: ScriptRunRecord,
        source: bytes,
        token: str,
        fresh_attempt: bool,
        worker_spec: WorkerSpec,
    ) -> ScriptRunRecord:
        backend = self.worker_backend
        if backend is None:
            msg = "Background script worker backend is unavailable."
            raise ScriptRunManagerError(msg)
        # Backends can stop waiting for non-allocating probes; still join worker creation before handing off the key.
        launch = asyncio.current_task()
        with worker_readiness_cancellation(
            is_process_shutdown=lambda: self._launch_cleanup_handed_off(run, launch),
        ) as stop_readiness:
            worker = await run_coroutine_until_complete(
                asyncio.to_thread(backend.ensure_worker, worker_spec),
                on_cancelled=stop_readiness,
            )
        await asyncio.to_thread(
            self.store.transition_run,
            run.run_id,
            state=ScriptRunState.STARTING,
            worker_id=worker.worker_id,
        )
        assigned = await asyncio.to_thread(self.store.get_run, run.run_id)
        if assigned.cancel_requested_at is not None:
            return await self._complete_cancel_before_spawn(assigned)
        workspace = _worker_workspace(context, worker)
        await self._snapshot_for_launch(
            run,
            workspace,
            source=source,
            token=token,
            fresh_attempt=fresh_attempt,
        )
        ready = await asyncio.to_thread(self.store.get_run, run.run_id)
        if ready.cancel_requested_at is not None:
            return await self._complete_cancel_before_spawn(ready)
        with agent_ai_policy_scope(context.current_config, ready.agent_name):
            config_snapshot = runner_config_snapshot(context.runtime_paths, context.config)
        try:
            await self.worker_client.launch(
                worker,
                run_id=run.run_id,
                source_digest=run.source_digest,
                gateway_url=self.gateway_url,
                max_runtime_seconds=run.max_runtime_seconds,
                entry=run.entry,
                state_scope_worker_key=worker_spec.state_scope_worker_key,
                private_agent_names=(
                    tuple(sorted(worker_spec.private_agent_names))
                    if worker_spec.private_agent_names is not None
                    else None
                ),
                config_snapshot=config_snapshot,
            )
        except BaseException as exc:
            if self._launch_cleanup_handed_off(run, launch):
                raise
            await self._preserve_ambiguous_launch(run.run_id)
            raise _AmbiguousLaunchError(exc) from exc
        return await self._settle_spawned_run(run)

    async def _settle_spawned_run(self, run: ScriptRunRecord) -> ScriptRunRecord:
        """Publish one spawned process or preserve a concurrent cancellation."""
        try:
            launched = await asyncio.to_thread(self.store.get_run, run.run_id)
            if launched.cancel_requested_at is not None:
                await self._preserve_ambiguous_launch(run.run_id)
                return await asyncio.to_thread(self.store.get_run, run.run_id)
            return await asyncio.to_thread(
                self.store.transition_run,
                run.run_id,
                state=ScriptRunState.RUNNING,
            )
        except asyncio.CancelledError as exc:
            if self._launch_cleanup_handed_off(run, asyncio.current_task()):
                raise
            with suppress(_AmbiguousLaunchError):
                await run_coroutine_until_complete(self._resolve_ambiguous_launch_failure(run, exc))
            # Like every ambiguous launch, the run stays retryable until its process exit is confirmed.
            raise _AmbiguousLaunchError(exc) from exc
        except BaseException as exc:
            return await self._resolve_ambiguous_launch_failure(run, exc)

    async def _resolve_ambiguous_launch_failure(self, run: ScriptRunRecord, failure: BaseException) -> ScriptRunRecord:
        if self._launch_cleanup_handed_off(run, asyncio.current_task()):
            raise failure
        run_id = run.run_id
        durable: ScriptRunRecord | None = None
        with suppress(Exception):
            durable = await asyncio.to_thread(self.store.get_run, run_id)
        if durable is not None and durable.cancel_requested_at is not None:
            if durable.state not in TERMINAL_SCRIPT_RUN_STATES:
                await self._preserve_ambiguous_launch(run_id)
                durable = await asyncio.to_thread(self.store.get_run, run_id)
            return durable
        await self._preserve_ambiguous_launch(run_id)
        raise _AmbiguousLaunchError(failure) from failure

    async def _preserve_ambiguous_launch(self, run_id: str) -> None:
        try:
            await self._terminate_durable_run_locked(run_id, force=True, reason=AMBIGUOUS_LAUNCH)
        except asyncio.CancelledError:
            raise
        except BaseException:
            logger.warning("script_ambiguous_launch_cancel_pending", run_id=run_id, exc_info=True)

    async def _launch_local(
        self,
        context: ToolExecutionContext,
        *,
        run: ScriptRunRecord,
        source: bytes,
        token: str,
        fresh_attempt: bool,
    ) -> ScriptRunRecord:
        workspace = await asyncio.to_thread(context.agent_workspace_root, create=True)
        snapshot = await self._snapshot_for_launch(
            run,
            workspace,
            source=source,
            token=token,
            fresh_attempt=fresh_attempt,
        )
        ready = await asyncio.to_thread(self.store.get_run, run.run_id)
        if ready.cancel_requested_at is not None:
            return await self._complete_cancel_before_spawn(ready)
        socket_path = await asyncio.to_thread(ensure_shell_supervisor)
        inherited_env = {**os.environ, **context.runtime_paths.process_env}
        environment = scrub_active_service_venv_env(inherited_env, process_env=inherited_env, cwd=workspace)
        # Keep our CLI on PATH without also exposing the service interpreter or package installers.
        launcher_bin = await asyncio.to_thread(local_agent_cli_bin_dir, context.runtime_paths.storage_root)
        environment["PATH"] = (
            subprocess_path_with_prepends(environment.get("PATH"), prepend_entries=(launcher_bin,)) or launcher_bin
        )
        try:
            refusal = await launch_supervised_script(
                socket_path,
                namespace=local_script_namespace(run.run_id),
                run_id=run.run_id,
                source_digest=run.source_digest,
                gateway_url=self.gateway_url,
                python_executable=sys.executable,
                environment=environment,
                snapshot=snapshot,
                workspace=workspace,
                max_runtime_seconds=run.max_runtime_seconds,
                entry=run.entry,
            )
        except BaseException as exc:
            return await self._resolve_ambiguous_launch_failure(run, exc)
        if refusal is not None:
            return await self._resolve_ambiguous_launch_failure(run, ScriptRunManagerError(refusal))
        return await self._settle_spawned_run(run)

    async def _owned_run(self, context: ToolExecutionContext, run_id: str) -> ScriptRunRecord:
        not_found = f"Background script '{run_id}' was not found."
        try:
            run = await asyncio.to_thread(self.store.get_run, run_id)
        except ScriptRunNotFoundError:
            raise ScriptRunManagerError(not_found) from None
        mine = run.agent_name == context.agent_name and run.owner_user_id == context.requester_id
        # A workflow's attempt is no script of its owner's: only its run starts and stops it.
        if not mine or run.run_kind != "script":
            raise ScriptRunManagerError(not_found)
        return run

    async def resolve_source(
        self,
        context: ToolExecutionContext,
        *,
        source: str | None,
        path: str | None,
        create_workspace: bool = True,
    ) -> bytes:
        """Return the bytes of one inline source, or of one file read inside the agent's workspace."""
        if (source is None) == (path is None):
            msg = "Provide exactly one of source or path."
            raise ScriptRunManagerError(msg)
        if source is not None:
            source_bytes = source.encode("utf-8")
        else:
            try:
                source_bytes = await asyncio.to_thread(
                    _read_workspace_source,
                    context,
                    path or "",
                    create_workspace=create_workspace,
                )
            except (OSError, ValueError) as exc:
                raise ScriptRunManagerError(str(exc)) from exc
        if not source_bytes:
            msg = "Background script source must not be empty."
            raise ScriptRunManagerError(msg)
        if len(source_bytes) > launch_contract.MAX_SOURCE_BYTES:
            msg = f"Background script source exceeds the {launch_contract.MAX_SOURCE_BYTES}-byte limit."
            raise ScriptRunManagerError(msg)
        return source_bytes

    async def _process_status(self, run: ScriptRunRecord) -> WorkerScriptStatus:
        if run.runtime == "monty":
            # The tick runner owns live checkouts; a reconciliation target has no guest process to inspect.
            return WorkerScriptStatus(state="unknown")
        if run.local_unsafe:
            socket_path = await asyncio.to_thread(ensure_shell_supervisor)
            return await supervised_script_status(
                socket_path,
                namespace=local_script_namespace(run.run_id),
                run_id=run.run_id,
            )
        worker = await self._worker_handle(run)
        if worker is None:
            return WorkerScriptStatus(state="unknown")
        return await self.worker_client.status(
            worker,
            run_id=run.run_id,
        )

    async def _apply_process_status(
        self,
        run: ScriptRunRecord,
        status: WorkerScriptStatus,
    ) -> ScriptRunRecord:
        if status.state == "running":
            backend = self.worker_backend_for(run)
            if run.worker_key is not None and backend is not None:
                await asyncio.to_thread(backend.touch_worker, run.worker_key)
            if run.state is ScriptRunState.STARTING:
                return await asyncio.to_thread(self.store.transition_run, run.run_id, state=ScriptRunState.RUNNING)
            return run
        observed = await self._record_observed_process_exit(run, status)
        return await self._finalize_observed_exit(observed)

    async def _record_observed_process_exit(
        self,
        run: ScriptRunRecord,
        status: WorkerScriptStatus,
    ) -> ScriptRunRecord:
        bounded_output = _bounded_output(status.output)
        if status.state == "unknown":
            reason = SUPERVISOR_UNAVAILABLE
            error = reason
        else:
            reason = PROCESS_EXIT_OBSERVED
            error = (
                None
                if status.exit_code == 0
                else bounded_output or f"Background script exited with code {status.exit_code}."
            )
        return await asyncio.to_thread(
            self.store.record_process_exit,
            run.run_id,
            exit_code=status.exit_code,
            error=error,
            output=bounded_output,
            cancellation_reason=reason,
        )

    async def _reconcile_revoked_process_run(
        self,
        run: ScriptRunRecord,
        *,
        force: bool,
    ) -> ScriptRunRecord:
        """Confirm and record process exit without satisfying broker or cleanup obligations."""
        if run.finished_at is not None:
            return run
        if run.runtime == "monty":
            return await asyncio.to_thread(
                self.store.record_process_exit,
                run.run_id,
                exit_code=None,
                error=None,
                output="",
                cancellation_reason=OWNER_CANCELLATION,
            )
        try:
            process_status = await self._terminate_and_confirm(run, force=force)
        except asyncio.CancelledError:
            raise
        except BaseException as process_error:
            try:
                return await self._retire_worker_to_confirm_exit(run)
            except BaseException as retirement_error:
                raise process_error from retirement_error
        if process_status.state == "running":
            msg = "Background script termination is not yet confirmed; retry cancellation."
            raise ScriptRunManagerError(msg)
        return await run_coroutine_until_complete(
            asyncio.to_thread(
                self.store.record_process_exit,
                run.run_id,
                exit_code=process_status.exit_code,
                error=(SUPERVISOR_UNAVAILABLE if process_status.state == "unknown" else None),
                output=_bounded_output(process_status.output),
                cancellation_reason=OWNER_CANCELLATION,
            ),
        )

    async def _retire_worker_to_confirm_exit(self, run: ScriptRunRecord) -> ScriptRunRecord:
        """Use exact dedicated-worker deletion as process-death proof when its HTTP runner is unreachable."""
        if run.local_unsafe:
            msg = "Unsafe-local script process exit cannot be confirmed through worker retirement."
            raise ScriptRunManagerError(msg)
        await self._retire_run_worker(run, retry="retry process reconciliation")
        return await run_coroutine_until_complete(
            asyncio.to_thread(
                self.store.record_process_exit,
                run.run_id,
                exit_code=None,
                error="Background script worker was retired after its runner became unavailable.",
                output="",
                cancellation_reason=OWNER_CANCELLATION,
            ),
        )

    async def _finalize_observed_exit(
        self,
        run: ScriptRunRecord,
        *,
        broker_revoked: bool = False,
    ) -> ScriptRunRecord:
        """Clean exact durable ownership before publishing an observed terminal outcome."""
        if run.finished_at is None:
            msg = "Background script process exit has not been observed durably."
            raise ScriptRunManagerError(msg)
        return await self._release_and_finalize(run, state=_terminal_state_for(run), broker_revoked=broker_revoked)

    async def _terminate_and_confirm(
        self,
        run: ScriptRunRecord,
        *,
        force: bool,
    ) -> WorkerScriptStatus:
        status, signal_error = await self._signal_and_wait(run, force=force)
        if status.state == "exited":
            return status
        if force or status.state != "running":
            if signal_error is not None:
                raise signal_error
            return status
        forced_status, force_error = await self._signal_and_wait(run, force=True)
        if forced_status.state == "exited":
            return forced_status
        if signal_error is not None:
            raise signal_error
        if force_error is not None:
            raise force_error
        return forced_status

    async def _signal_and_wait(
        self,
        run: ScriptRunRecord,
        *,
        force: bool,
    ) -> tuple[WorkerScriptStatus, BaseException | None]:
        signal_error: BaseException | None = None
        try:
            receipt = await self._signal_process(run, force=force)
            _validate_cancel_receipt(receipt)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            signal_error = exc
        try:
            status = await self._wait_for_process_exit(run)
        except BaseException as status_error:
            if signal_error is not None:
                raise signal_error from status_error
            raise
        return status, signal_error

    async def _wait_for_process_exit(self, run: ScriptRunRecord) -> WorkerScriptStatus:
        deadline = asyncio.get_running_loop().time() + self.cancellation_grace_seconds
        while True:
            status = await self._process_status(run)
            if status.state != "running":
                return status
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return status
            await asyncio.sleep(min(self.cancellation_poll_interval_seconds, remaining))

    async def _signal_process(self, run: ScriptRunRecord, *, force: bool) -> WorkerScriptCancel:
        if run.local_unsafe:
            socket_path = await asyncio.to_thread(ensure_shell_supervisor)
            return await signal_supervised_script(
                socket_path,
                namespace=local_script_namespace(run.run_id),
                run_id=run.run_id,
                force=force,
            )
        worker = await self._worker_handle(run)
        if worker is None:
            return WorkerScriptCancel(cancel_requested=False, already_finished=False, unknown_handle=True)
        return await self.worker_client.cancel(
            worker,
            run_id=run.run_id,
            force=force,
        )

    async def _worker_handle(self, run: ScriptRunRecord) -> WorkerHandle | None:
        backend = self.worker_backend_for(run)
        if backend is None and run.worker_id is not None:
            msg = "Background script worker backend is unavailable; retry reconciliation."
            raise ScriptRunManagerError(msg)
        if backend is None or run.worker_id is None or run.worker_key is None:
            return None
        worker = await asyncio.to_thread(backend.get_worker, run.worker_key)
        return worker if worker is not None and worker.worker_id == run.worker_id else None

    def worker_backend_for(self, run: ScriptRunRecord) -> WorkerBackend | None:
        """Return the published backend only when it is the run's exact owning cleanup backend."""
        backend = self.worker_backend
        if (
            backend is None
            or run.worker_backend_locator is None
            or backend.cleanup_locator != run.worker_backend_locator
        ):
            return None
        return backend

    def _run_lock(self, run_id: str) -> asyncio.Lock:
        lock = self._run_locks.get(run_id)
        if lock is None:
            lock = asyncio.Lock()
            self._run_locks[run_id] = lock
        return lock

    async def _snapshot_for_launch(
        self,
        run: ScriptRunRecord,
        workspace: Path,
        *,
        source: bytes,
        token: str,
        fresh_attempt: bool,
    ) -> ScriptSnapshot:
        """Record the cleanup locator and finish writing the snapshot before reconciliation can take ownership."""
        locator = _snapshot_locator(self.store.storage_root, workspace, run.run_id)
        await asyncio.to_thread(self.store.record_snapshot_locator, run.run_id, locator)
        return await run_coroutine_until_complete(
            asyncio.to_thread(
                _write_snapshot,
                workspace,
                run.run_id,
                source=source,
                token=token,
                fresh_attempt=fresh_attempt,
            ),
        )

    async def _cleanup_owned_resources(self, run: ScriptRunRecord) -> None:
        if run.runtime == "monty":
            return
        if run.local_unsafe:
            if run.worker_key is not None or run.worker_id is not None:
                msg = "Unsafe-local script run cannot own a dedicated worker."
                raise ScriptRunManagerError(msg)
            if run.snapshot_locator is not None:
                cleaned = await asyncio.to_thread(_remove_snapshot, self.store.storage_root, run.snapshot_locator)
                if not cleaned:
                    msg = "Background script snapshot cleanup is pending."
                    raise ScriptRunManagerError(msg)
            return
        await self._retire_run_worker(run, retry="retry cleanup")

    async def _retire_run_worker(self, run: ScriptRunRecord, *, retry: str) -> None:
        """Retire the dedicated worker this run owns, through the backend that owns it."""
        worker_key = run.worker_key
        if worker_key is None or not script_worker_key_belongs_to_run(worker_key, run.run_id):
            msg = "Background script dedicated worker ownership is invalid."
            raise ScriptRunManagerError(msg)
        backend = self.worker_backend_for(run)
        if backend is None:
            msg = f"Background script worker backend is unavailable; {retry}."
            raise ScriptRunManagerError(msg)
        await asyncio.to_thread(_require_script_worker_backend(backend).retire_worker, worker_key)


def unsupported_private_script_worker_scope_message(config: Config, agent_name: str) -> str | None:
    """Return an error sentence if ``agent_name`` is a private agent whose worker scope cannot run background scripts."""
    agent_config = config.get_agent(agent_name)
    if agent_config.private is not None and agent_policy(config, agent_name).effective_execution_scope != "user_agent":
        return "Background-script workers for private agents require private.per=user_agent."
    return None


def _require_supported_private_script_worker_scope(context: ToolExecutionContext) -> None:
    if message := unsupported_private_script_worker_scope_message(context.config, context.agent_name):
        raise ScriptRunManagerError(message)


def _resolve_script_resource_profile(
    backend: object,
    requested_profile: ScriptResourceProfileName | None,
) -> tuple[ScriptResourceProfileName | None, dict[str, str], dict[str, str]]:
    if not isinstance(backend, _ScriptResourceProfileBackend):
        if requested_profile is not None:
            msg = "Resource profiles require a worker backend that advertises enforceable profiles."
            raise ScriptRunManagerError(msg)
        return None, {}, {}
    profiles = backend.script_resource_profiles()
    selected = requested_profile or profiles.default_profile
    profile = profiles.profiles[selected]
    return selected, dict(profile.requests), dict(profile.limits)


def _worker_workspace(context: ToolExecutionContext, worker: WorkerHandle) -> Path:
    state_root = worker.debug_metadata.get("state_root")
    if state_root is not None:
        root = Path(state_root)
    elif (state_subpath := worker.debug_metadata.get("state_subpath")) is not None:
        root = context.runtime_paths.storage_root / state_subpath
    else:
        msg = "Background script worker must expose a primary-visible state root or subpath."
        raise ScriptRunManagerError(msg)
    resolved_storage_root = context.runtime_paths.storage_root.expanduser().resolve()
    try:
        resolved_root = resolve_path_within_root(resolved_storage_root, root.expanduser(), symlinks="internal")
    except ValueError as exc:
        msg = "Background script worker state root must stay inside primary storage."
        raise ScriptRunManagerError(msg) from exc
    workspace = resolved_root / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        resolved_workspace = resolve_path_within_root(resolved_root, workspace, symlinks="internal")
    except ValueError as exc:
        msg = "Background script workspace must stay inside its worker state root."
        raise ScriptRunManagerError(msg) from exc
    return resolved_workspace


def _read_workspace_source(
    context: ToolExecutionContext,
    relative_path: str,
    *,
    create_workspace: bool = True,
) -> bytes:
    """Read one script source, cut one byte past the limit, through no-follow workspace descriptors."""
    workspace = context.agent_workspace_root(create=create_workspace)
    relative = Path(relative_path)
    if relative.is_absolute() or relative == Path() or ".." in relative.parts:
        msg = "Script source path must stay within the workspace root."
        raise ValueError(msg)
    return read_regular_file_within_root(
        workspace,
        relative,
        max_bytes=launch_contract.MAX_SOURCE_BYTES + 1,
        truncate=True,
    )


def _snapshot_locator(storage_root: Path, workspace: Path, run_id: str) -> str:
    try:
        run_dir = resolve_path_within_root(
            storage_root,
            workspace / launch_contract.snapshot_dir(run_id),
            symlinks="internal",
        )
        return run_dir.relative_to(storage_root).as_posix()
    except ValueError as exc:
        msg = "Background script snapshot must stay inside primary storage."
        raise ScriptRunManagerError(msg) from exc


def _write_snapshot(
    workspace: Path,
    run_id: str,
    *,
    source: bytes,
    token: str,
    fresh_attempt: bool = False,
) -> ScriptSnapshot:
    """Publish one run's launch snapshot in a fresh directory below the workspace."""
    relative_dir = launch_contract.snapshot_dir(run_id)
    workspace.mkdir(parents=True, exist_ok=True)
    with open_directory_within_root(workspace, relative_dir.parent, create=True, mode=0o700) as parent_fd:
        os.mkdir(relative_dir.name, mode=0o700, dir_fd=parent_fd)
    source_path = relative_dir / launch_contract.SOURCE_FILE_NAME
    capability_path = relative_dir / launch_contract.CAPABILITY_FILE_NAME
    write_file_within_root(workspace, source_path, source, exclusive=True)
    write_file_within_root(workspace, capability_path, token.encode("utf-8"), exclusive=True)
    if fresh_attempt:
        write_file_within_root(workspace, relative_dir / launch_contract.FRESH_ATTEMPT_FILE_NAME, b"", exclusive=True)
    return ScriptSnapshot(root=workspace, source=workspace / source_path, capability=workspace / capability_path)


def _remove_snapshot(storage_root: Path, locator: str) -> bool:
    """Recursively remove one descriptor-bound run snapshot without following symlinks."""
    relative = Path(locator)
    try:
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            return False
        with open_directory_within_root(storage_root, relative.parent) as directory:
            remove_directory_tree_at(directory, relative.name)
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        return False
    return True


def _validate_cancel_receipt(receipt: WorkerScriptCancel) -> None:
    if receipt.cancel_requested or receipt.already_finished or receipt.unknown_handle:
        return
    msg = "Worker returned an empty script cancellation receipt."
    raise ScriptRunManagerError(msg)


def _runtime_expired(run: ScriptRunRecord, *, now: datetime) -> bool:
    started = datetime.fromisoformat(run.started_at or run.created_at)
    return (now - started).total_seconds() >= run.max_runtime_seconds


def _validate_run_options(
    *,
    run_kind: RunKind,
    run_id: str | None,
    max_runtime_seconds: int | None,
    effective_limits: ScriptRunLimits,
) -> tuple[str, int]:
    if max_runtime_seconds is not None and max_runtime_seconds <= 0:
        msg = "max_runtime_seconds must be positive."
        raise ScriptRunManagerError(msg)
    if run_id is not None:
        try:
            resolved_run_id = validated_script_run_id(run_id)
        except ValueError as exc:
            raise ScriptRunManagerError(str(exc)) from exc
    else:
        resolved_run_id = f"script-{uuid.uuid4().hex}"
    resolved_max_runtime = (
        max_runtime_seconds
        if max_runtime_seconds is not None
        else (
            _WORKFLOW_ATTEMPT_SECONDS
            if run_kind == "workflow"
            else max(1, round(effective_limits.max_runtime_hours * 60 * 60))
        )
    )
    return resolved_run_id, resolved_max_runtime


def _validated_name(name: str | None) -> str | None:
    if name is None:
        return None
    normalized = name.strip()
    if not normalized:
        return None
    if len(normalized) > 120:
        msg = "Background script name must be at most 120 characters."
        raise ScriptRunManagerError(msg)
    return normalized


def _bounded_error(exc: BaseException) -> str:
    return failure_text(exc).encode("utf-8")[:MAX_RUN_ERROR_BYTES].decode("utf-8", errors="ignore")


def _bounded_output(output: str) -> str:
    encoded = output.encode("utf-8")
    if len(encoded) <= MAX_RUN_OUTPUT_BYTES:
        return output
    return encoded[-MAX_RUN_OUTPUT_BYTES:].decode("utf-8", errors="ignore")


def _raise_concurrent_run_limit() -> None:
    msg = "Background script concurrent-run limit exceeded."
    raise ScriptRunManagerError(msg)


def _unsupported_script_worker_backend_for_kind(
    backend_kind: WorkerBackendKind,
    runtime_paths: RuntimePaths,
) -> str | None:
    if backend_kind is WorkerBackendKind.STATIC_RUNNER:
        return _STATIC_RUNNER_SCRIPT_ERROR
    if backend_kind is WorkerBackendKind.KUBERNETES and not script_gateway_isolated(runtime_paths):
        return _KUBERNETES_GATEWAY_SCRIPT_ERROR
    if not (
        (runtime_paths.env_value("MINDROOM_SCRIPT_GATEWAY_URL") or "").strip() or configured_public_url(runtime_paths)
    ):
        return _MISSING_SCRIPT_GATEWAY_URL_ERROR
    return None


def unsupported_script_worker_backend_message(runtime_paths: RuntimePaths) -> str | None:
    """Return an error sentence if configured worker backend cannot launch background scripts."""
    try:
        backend_kind = worker_backend_kind(runtime_paths)
    except WorkerBackendError as exc:
        return str(exc)
    return _unsupported_script_worker_backend_for_kind(backend_kind, runtime_paths)


def _require_script_worker_backend(
    backend: WorkerBackend | None,
) -> RetiringWorkerBackend:
    if backend is None:
        msg = "Background script worker backend is unavailable."
        raise ScriptRunManagerError(msg)
    if isinstance(backend, StaticSandboxRunnerBackend):
        raise ScriptRunManagerError(_STATIC_RUNNER_SCRIPT_ERROR)
    if backend.cleanup_locator is None:
        msg = "Background script worker backend has no durable cleanup locator."
        raise ScriptRunManagerError(msg)
    if not isinstance(backend, RetiringWorkerBackend):
        msg = "Background script worker backend does not support exact worker retirement."
        raise ScriptRunManagerError(msg)
    return backend


def _require_script_launch_backend(
    backend: WorkerBackend | None,
    runtime_paths: RuntimePaths,
) -> RetiringWorkerBackend:
    admitted_backend = _require_script_worker_backend(backend)
    if (backend_kind := worker_backend_kind(runtime_paths)) is WorkerBackendKind.KUBERNETES and (
        message := _unsupported_script_worker_backend_for_kind(backend_kind, runtime_paths)
    ) is not None:
        raise ScriptRunManagerError(message)
    return admitted_backend


def _terminal_state_for(run: ScriptRunRecord) -> ScriptRunState:
    if run.cancellation_reason in INTERRUPTION_REASONS:
        return ScriptRunState.INTERRUPTED
    if run.finished_at is None or run.cancellation_reason != PROCESS_EXIT_OBSERVED:
        return ScriptRunState.CANCELLED
    return ScriptRunState.EXITED if run.exit_code == 0 else ScriptRunState.FAILED
