"""Generic proxy wrapper for routing tool calls to a sandbox runner service."""

from __future__ import annotations

import asyncio
import base64
import binascii
import functools
import hashlib
import inspect
import math
import os
import re
import secrets
import weakref
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, cast

import httpx

from mindroom.ai_policy import narrowed_ai_policy
from mindroom.browser.call_limit import browser_request_budget_seconds
from mindroom.config.worker_backend import (
    WorkerBackendError,
    WorkerBackendKind,
    auxiliary_scratch_selected,
    scratch_workers_enabled,
    worker_backend_kind,
)
from mindroom.constants import (
    EXECUTION_ENV_TOOL_NAMES,
    RETAINED_MEDIA_MAX_BYTES,
    build_execution_tool_env,
)
from mindroom.egress_broker.agent_scope import egress_agent_scope
from mindroom.egress_broker.env import egress_broker_enabled
from mindroom.runtime_env_policy import (
    KUBERNETES_POD_LIMIT_ENV_NAMES,
    scrub_active_service_venv_env,
    scrub_active_service_venv_path_prepends,
)
from mindroom.shell.background_scope import current_shell_background_scope
from mindroom.shell.policy import shell_request_budget_seconds
from mindroom.timing import reply_timing_binding
from mindroom.tool_system.context_scope import (
    current_tool_call,
    get_detached_requester_context,
    get_tool_runtime_context,
)
from mindroom.tool_system.declarations import SupportsPrimaryCallPlacement, SupportsPrimaryShellEnvironment
from mindroom.tool_system.dedicated_threads import WORKER_PROXY_CALL_EXECUTOR
from mindroom.tool_system.media_transport import decode_media_result, is_media_result_envelope
from mindroom.tool_system.placement import primary_owns_tool_settings, sandbox_proxy_config, tool_placement
from mindroom.tool_system.progress import report_tool_metadata, structured_result_requested, structured_tool_result
from mindroom.tool_system.runtime_context import (
    WorkerProgressEvent,
    WorkerProgressPump,
    current_execution_identity,
    get_call_output_stream,
    get_call_progress_sink,
    get_worker_progress_pump,
    live_runtime_config,
    note_call_cancelled_never_ran,
    note_call_refusal,
)
from mindroom.tool_system.sync_entrypoint import run_sync_tool_entrypoint
from mindroom.tool_system.tool_environment import ToolEnvironment, current_tool_environment, current_worker_env
from mindroom.tool_system.tool_function import (
    OUTPUT_PATH_ARGUMENT,
    ToolOutcome,
    ToolReceiptText,
    ToolValue,
    normalize_output_path_argument,
)
from mindroom.tool_system.worker_proxy_client import (
    STOP_CONFIRMATION_SECONDS,
    WorkerCallCancellation,
    WorkerProxyClientConfig,
    execute_worker_proxy_request,
    post_worker_proxy_request,
    record_proxy_response_failure_for_worker,
    strip_primary_shell_settings,
    to_json_compatible,
    worker_request_headers,
)
from mindroom.tool_system.worker_routing import (
    ResolvedWorkerTarget,
    ToolExecutionIdentity,
    build_agent_toolkit_worker_target,
    normal_worker_key,
    placement_worker_key,
    serialize_tool_execution_identity,
)
from mindroom.trafilatura_call_limit import trafilatura_request_budget_seconds
from mindroom.workers.command_files import (
    command_workspace,
    encode_workspace_files,
    publish_workspace_files,
    require_new_files,
)
from mindroom.workers.models import (
    SANDBOX_ALLOWED_TOOLKITS,
    ProgressSink,
    WorkerHandle,
    WorkerReadyProgress,
    WorkerSandboxConfig,
    WorkerSpec,
    normalize_sandbox_runner_api_root,
    worker_api_root,
)
from mindroom.workers.named import (
    NamedWorkerCall,
    NamedWorkerError,
    ensure_named_worker,
    named_shell_refusal,
    named_worker_call,
    require_worker_command_approval,
    sandbox_mount_relative_path,
)
from mindroom.workers.placements import (
    ThreadWorkerPlacement,
    WorkerPlacement,
    bound_sandbox_placement,
    placement_for_session,
)
from mindroom.workers.protocol import (
    WORKER_PROTOCOL_VERSION,
    CallEnvironment,
    ExecuteRequest,
    SaveAttachmentRequest,
    SaveAttachmentResponse,
    ViewFileRequest,
    ViewFileResponse,
    WorkerFileBatch,
    WorkerFileRequest,
    WorkerFileSelection,
    WorkerRoute,
)
from mindroom.workers.runtime import idle_worker_cleanup_runs, lease_primary_worker_manager, worker_config_snapshot

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from contextlib import AbstractAsyncContextManager

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.timing import ReplyTimingBinding
    from mindroom.tool_system.placement import SandboxProxyConfig
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.workers.backend import WorkerBackend
    from mindroom.workers.backends.static_runner import StaticSandboxRunnerBackend
    from mindroom.workers.runtime import PrimaryWorkerManagerLease

INLINE_ATTACHMENT_BYTES_ENV = "MINDROOM_ATTACHMENT_INLINE_SAVE_MAX_BYTES"


@dataclass(frozen=True)
class WorkerAttachmentSaveReceipt:
    """Receipt returned after writing attachment bytes into a worker workspace."""

    worker_path: str
    size_bytes: int
    sha256: str


def decode_attachment_save_bytes(*, bytes_b64: str, sha256: str, size_bytes: int) -> bytes | str:
    """Decode and integrity-check one save-attachment payload."""
    if type(size_bytes) is not int or size_bytes < 0:
        return "Attachment size_bytes must be a non-negative integer."
    try:
        payload_bytes = base64.b64decode(bytes_b64.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error):
        return "Attachment bytes are not valid base64."
    if len(payload_bytes) != size_bytes:
        return "Attachment byte length does not match the request receipt."
    actual_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    if not secrets.compare_digest(actual_sha256, sha256):
        return "Attachment SHA256 does not match the request payload."
    return payload_bytes


def _validate_attachment_save_receipt(
    data: SaveAttachmentResponse,
    *,
    requested_path: str,
    byte_count: int,
    sha256: str,
) -> WorkerAttachmentSaveReceipt | str:
    """Validate one successful worker save response against the sent bytes."""
    worker_path = data.worker_path
    response_size = data.size_bytes
    response_sha256 = data.sha256
    if worker_path is None or response_size is None or response_size < 0 or response_sha256 is None:
        return "Sandbox save-attachment response is missing its receipt fields."
    if worker_path != requested_path:
        return "Sandbox save-attachment response path does not match the requested workspace path."
    if response_size != byte_count:
        return "Sandbox save-attachment response size does not match the sent bytes."
    if not secrets.compare_digest(response_sha256, sha256):
        return "Sandbox save-attachment response SHA256 does not match the sent bytes."
    return WorkerAttachmentSaveReceipt(
        worker_path=worker_path,
        size_bytes=response_size,
        sha256=response_sha256,
    )


def inline_attachment_byte_limit(runtime_paths: RuntimePaths) -> int:
    """Return the hard cap for inline primary-to-worker attachment saves, by default the retained media limit."""
    raw_value = runtime_paths.env_value(INLINE_ATTACHMENT_BYTES_ENV, default=str(RETAINED_MEDIA_MAX_BYTES))
    try:
        limit = int(raw_value)
    except ValueError:
        return RETAINED_MEDIA_MAX_BYTES
    if limit <= 0:
        return RETAINED_MEDIA_MAX_BYTES
    return limit


def worker_proxy_client_config(
    proxy_config: SandboxProxyConfig,
    runtime_paths: RuntimePaths,
    *,
    request_budget_seconds: float = 0.0,
) -> WorkerProxyClientConfig:
    """Return how a request reaches its worker or the shared runner under these proxy settings."""
    return WorkerProxyClientConfig(
        proxy_url=proxy_config.proxy_url,
        proxy_token=proxy_config.proxy_token,
        # A call the runner lets run longer than the proxy timeout keeps the primary waiting for its answer.
        proxy_timeout_seconds=max(proxy_config.proxy_timeout_seconds, request_budget_seconds),
        credential_lease_ttl_seconds=proxy_config.credential_lease_ttl_seconds,
        credential_policy=proxy_config.credential_policy,
        lease_tool_credentials=worker_backend_kind(runtime_paths) is WorkerBackendKind.STATIC_RUNNER,
    )


def worker_route(
    *,
    runtime_paths: RuntimePaths,
    runtime_config: Config | None,
    tool_name: str,
    function_name: str,
    worker_target: ResolvedWorkerTarget | None,
    worker_manager: WorkerBackend,
    base_dir: str | None,
    progress_sink: ProgressSink | None = None,
    start: bool = True,
    named: NamedWorkerCall | None = None,
    sandbox_required: bool = False,
    expected_sandbox: WorkerSandboxConfig | None = None,
) -> tuple[WorkerRoute, WorkerHandle | None]:
    """Return the route of one request, ensuring the dedicated worker that serves it.

    ``base_dir`` is the calling agent's tool workspace in this primary's paths; a request that names a worker
    carries it relative to the shared storage root, which the worker mounts at its own path.
    Without ``start``, a dedicated worker is never started, only looked up and marked used: its handle, None while
    its backend knows none. The shared runner starts nothing, so its worker is ensured either way.
    ``named`` routes the request to the worker its call names instead of the agent's normal worker.
    """
    placement = _resolve_call_placement(
        worker_target,
        sandbox_required=sandbox_required,
        expected_sandbox=expected_sandbox,
    )
    route, worker_handle, _ = _worker_route_with_sandbox(
        runtime_paths=runtime_paths,
        runtime_config=runtime_config,
        tool_name=tool_name,
        function_name=function_name,
        worker_target=worker_target,
        worker_manager=worker_manager,
        base_dir=base_dir,
        progress_sink=progress_sink,
        start=start,
        named=named,
        placement=placement,
    )
    return route, worker_handle


def _worker_route_with_sandbox(
    *,
    runtime_paths: RuntimePaths,
    runtime_config: Config | None,
    tool_name: str,
    function_name: str,
    worker_target: ResolvedWorkerTarget | None,
    worker_manager: WorkerBackend,
    base_dir: str | None,
    placement: WorkerPlacement | None,
    progress_sink: ProgressSink | None = None,
    start: bool = True,
    named: NamedWorkerCall | None = None,
) -> tuple[WorkerRoute, WorkerHandle | None, WorkerSandboxConfig | None]:
    worker_scope = worker_target.worker_scope if worker_target is not None else None
    execution_identity = worker_target.execution_identity if worker_target is not None else None
    routing_agent_name = worker_target.routing_agent_name if worker_target is not None else None
    if placement is not None and placement.sandbox is not None:
        if worker_backend_kind(runtime_paths) is not WorkerBackendKind.KUBERNETES:
            msg = "Sandboxed subagent requires the kubernetes worker backend."
            raise RuntimeError(msg)
        if worker_scope is None:
            msg = "Sandboxed subagent requires a worker-scoped tool route."
            raise RuntimeError(msg)
    if isinstance(placement, ThreadWorkerPlacement) and named is None:
        if not worker_backend_kind(runtime_paths).dedicated:
            msg = "Thread worker placement requires a dedicated worker backend."
            raise RuntimeError(msg)
        if start and not idle_worker_cleanup_runs(runtime_paths):
            msg = "Thread workers require idle worker cleanup to be running (MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS)."
            raise RuntimeError(msg)
    spec = _resolve_base_worker_spec(
        worker_target,
        tool_name=tool_name,
        function_name=function_name,
        runtime_paths=runtime_paths,
        worker_manager=worker_manager,
    )
    private_agent_names = spec.private_agent_names if spec is not None else None
    if spec is not None:
        # The runner launches a streamed command itself, without the runtime that a worker's setup prepares.
        streamed = tool_name == "shell" and get_call_output_stream() is not None
        spec = _placed_worker_spec(spec, placement=placement, named=named)
        spec = replace(
            spec,
            wait_for_setup=not streamed,
            sandbox_agent_name=(
                routing_agent_name
                if worker_scope == "user" and spec.sandbox is not None and spec.sandbox.mount_dir is not None
                else None
            ),
        )
    _assert_sandbox_spec(placement, spec)
    scratch = (named is not None and named.auxiliary_scratch) or scratch_workers_enabled(runtime_paths)
    if scratch and (
        tool_name not in SANDBOX_ALLOWED_TOOLKITS or (named is None and (spec is None or spec.sandbox is None))
    ):
        msg = "Off-cluster workers only run explicitly placed sandbox tools."
        raise WorkerBackendError(msg)
    worker_handle = None
    if spec is not None:
        worker_handle, spec = _ensure_route_worker(
            spec,
            named=named,
            worker_manager=worker_manager,
            runtime_paths=runtime_paths,
            runtime_config=runtime_config,
            private_agent_names=private_agent_names,
            progress_sink=progress_sink,
            start=start,
        )
        # Check the admitted spec independently of the spec requested above.
        _assert_sandbox_spec(placement, spec)
    route = (
        _scratch_worker_route(worker_handle)
        if scratch
        else WorkerRoute(
            protocol=WORKER_PROTOCOL_VERSION,
            worker_key=spec.worker_key if spec is not None else None,
            worker_scope=worker_scope,
            routing_agent_name=routing_agent_name,
            execution_identity=(
                serialize_tool_execution_identity(execution_identity) if execution_identity is not None else None
            ),
            private_agent_names=sorted(private_agent_names) if private_agent_names is not None else None,
            config_snapshot=runner_config_snapshot(runtime_paths, runtime_config),
            base_dir=_resolve_route_base_dir(
                base_dir,
                spec=spec,
                runtime_paths=runtime_paths,
                runtime_config=runtime_config,
                private_agent_names=private_agent_names,
            ),
        )
    )
    return route, worker_handle, spec.sandbox if spec is not None else None


def _scratch_worker_route(handle: WorkerHandle | None) -> WorkerRoute:
    """Shell and filesystem need only the runner pin and explicit empty workspace visibility in scratch."""
    runner_key = handle.runner_worker_key if handle is not None else None
    if handle is not None and runner_key is None:
        msg = "Off-cluster scratch worker is missing its runner identity."
        raise WorkerBackendError(msg)
    return WorkerRoute(protocol=WORKER_PROTOCOL_VERSION, worker_key=runner_key, private_agent_names=[])


def _assert_sandbox_spec(
    placement: WorkerPlacement | None,
    spec: WorkerSpec | None,
) -> None:
    if placement is None or placement.sandbox is None:
        return
    if spec is None:
        msg = "Sandboxed subagent requires a worker-scoped tool route."
        raise RuntimeError(msg)
    if (
        spec.sandbox != placement.sandbox
        or spec.resource_profile != placement.resource_profile
        or spec.mirror_grantable_credentials
        or spec.state_scope_worker_key is None
        or spec.worker_key != placement_worker_key(spec.state_scope_worker_key, placement)
    ):
        msg = "Sandboxed subagent worker spec does not match its required sandbox placement."
        raise RuntimeError(msg)


def _resolve_base_worker_spec(
    worker_target: ResolvedWorkerTarget | None,
    *,
    tool_name: str,
    function_name: str,
    runtime_paths: RuntimePaths,
    worker_manager: WorkerBackend,
) -> WorkerSpec | None:
    worker_scope = worker_target.worker_scope if worker_target is not None else None
    if worker_scope is None:
        if worker_backend_kind(runtime_paths).dedicated:
            unscoped_key = normal_worker_key(worker_target) if worker_target is not None else None
            if unscoped_key is None:
                msg = (
                    f"Unscoped worker-routed tool '{tool_name}.{function_name}' requires an agent name "
                    "when using a dedicated worker backend."
                )
                raise RuntimeError(msg)
            return WorkerSpec(unscoped_key)
        cast("StaticSandboxRunnerBackend", worker_manager).require_compatible_runner()
        return None
    if worker_target is None or worker_target.execution_identity is None:
        msg = f"Worker-routed tool '{tool_name}.{function_name}' requires execution identity context."
        raise RuntimeError(msg)
    if worker_scope == "user_agent" and worker_target.private_agent_names is None:
        msg = (
            f"Worker-routed tool '{tool_name}.{function_name}' with scope 'user_agent' "
            "requires explicit private visibility."
        )
        raise RuntimeError(msg)
    if worker_target.worker_key is None:
        msg = (
            f"Worker scope '{worker_scope}' for tool '{tool_name}.{function_name}' "
            "could not be resolved from the current execution identity."
        )
        raise RuntimeError(msg)
    private_agent_names = worker_target.private_agent_names if worker_scope == "user_agent" else None
    return WorkerSpec(worker_target.worker_key, private_agent_names=private_agent_names)


def _ensure_route_worker(
    spec: WorkerSpec,
    *,
    named: NamedWorkerCall | None,
    worker_manager: WorkerBackend,
    runtime_paths: RuntimePaths,
    runtime_config: Config | None,
    private_agent_names: frozenset[str] | None,
    progress_sink: ProgressSink | None,
    start: bool,
) -> tuple[WorkerHandle | None, WorkerSpec]:
    state_scope_key = spec.state_scope_worker_key or spec.worker_key
    validate_mount = functools.partial(
        sandbox_mount_relative_path,
        storage_root=runtime_paths.storage_root,
        worker_key=state_scope_key,
        private_agent_names=private_agent_names,
        config=runtime_config,
        sandbox_agent_name=spec.sandbox_agent_name,
        validate=True,
    )
    sandbox = named.locked_sandbox(state_scope_key) if named is not None else spec.sandbox
    if sandbox is not None and sandbox.mount_dir is not None:
        validate_mount(sandbox=sandbox)
    if named is not None:
        handle, effective_spec = ensure_named_worker(worker_manager, spec, named, progress_sink=progress_sink)
        # A competing call can lock a different sandbox before this call is admitted.
        admitted = effective_spec.sandbox
        if admitted is not None and admitted.mount_dir is not None and admitted != sandbox:
            validate_mount(sandbox=admitted)
        return handle, effective_spec
    if start or not worker_backend_kind(runtime_paths).dedicated:
        return worker_manager.ensure_worker(spec, progress_sink=progress_sink), spec
    return worker_manager.touch_worker(spec.worker_key), spec


def _resolve_route_base_dir(
    base_dir: str | None,
    *,
    spec: WorkerSpec | None,
    runtime_paths: RuntimePaths,
    runtime_config: Config | None,
    private_agent_names: frozenset[str] | None,
) -> str | None:
    if spec is not None and spec.sandbox is not None:
        sandbox_rel = sandbox_mount_relative_path(
            storage_root=runtime_paths.storage_root,
            worker_key=spec.state_scope_worker_key or spec.worker_key,
            private_agent_names=private_agent_names,
            config=runtime_config,
            sandbox=spec.sandbox,
            sandbox_agent_name=spec.sandbox_agent_name,
            validate=False,
        )
        return sandbox_rel.as_posix() if sandbox_rel is not None else None
    return _route_base_dir(
        base_dir,
        shared_storage_root=runtime_paths.storage_root,
        keyed=spec is not None,
    )


def _resolve_call_placement(
    worker_target: ResolvedWorkerTarget | None,
    *,
    sandbox_required: bool = False,
    expected_sandbox: WorkerSandboxConfig | None = None,
) -> WorkerPlacement | None:
    """Resolve and verify the effective dedicated/sandbox worker placement for one call, failing closed on mismatch."""
    execution_identity = worker_target.execution_identity if worker_target is not None else None
    target_placement = worker_target.placement if worker_target is not None else None
    bound_sandbox = bound_sandbox_placement()
    if bound_sandbox is not None and (execution_identity is None or execution_identity.session_id != bound_sandbox[0]):
        msg = "Sandboxed subagent tool call session does not match active sandbox placement."
        raise RuntimeError(msg)
    session_placement = placement_for_session(execution_identity.session_id) if execution_identity is not None else None
    if (
        target_placement is not None
        and session_placement is not None
        and (target_placement.sandbox is not None or session_placement.sandbox is not None)
        and target_placement != session_placement
    ):
        msg = "Sandboxed subagent worker placement does not match active session placement."
        raise RuntimeError(msg)
    placement = (
        session_placement or target_placement
        if isinstance(target_placement, ThreadWorkerPlacement)
        else target_placement or session_placement
    )
    if sandbox_required or expected_sandbox is not None:
        if placement is None or placement.sandbox is None:
            msg = "Sandboxed subagent tool call requires an active sandbox placement."
            raise RuntimeError(msg)
        if expected_sandbox is not None and placement.sandbox != expected_sandbox:
            msg = "Sandboxed subagent tool call sandbox placement does not match the toolkit's expected sandbox."
            raise RuntimeError(msg)
    return placement


def _placed_worker_spec(
    normal_spec: WorkerSpec,
    *,
    placement: WorkerPlacement | None,
    named: NamedWorkerCall | None,
) -> WorkerSpec:
    """Pin the worker runtime to a placement or name, keeping its normal worker's state scope."""
    sandbox = placement.sandbox if placement is not None else None
    if named is not None:
        if sandbox is not None:
            msg = "Named workers cannot be used inside a sandboxed subagent."
            raise NamedWorkerError(msg)
        return named.worker_spec(normal_spec)
    if placement is None:
        return normal_spec
    return replace(
        normal_spec,
        worker_key=placement_worker_key(normal_spec.worker_key, placement),
        state_scope_worker_key=normal_spec.worker_key,
        resource_profile=placement.resource_profile,
        sandbox=sandbox if sandbox is not None else normal_spec.sandbox,
        mirror_grantable_credentials=sandbox is None and normal_spec.mirror_grantable_credentials,
    )


def _route_base_dir(base_dir: str | None, *, shared_storage_root: Path, keyed: bool) -> str | None:
    """Spell ``base_dir`` relative to the shared storage root for a request that names a worker."""
    if base_dir is None or not keyed:
        return base_dir
    path = Path(base_dir).expanduser()
    if not path.is_absolute():
        return base_dir
    try:
        return path.resolve().relative_to(shared_storage_root.resolve()).as_posix()
    except ValueError:
        return base_dir


def runner_config_snapshot(runtime_paths: RuntimePaths, runtime_config: Config | None) -> dict[str, object] | None:
    """Return the live config fields runners resolve, for one runner or worker request.

    Static and Kubernetes runners resolve agents from this snapshot. Docker workers read their
    projected startup file with paths rewritten for the container and only need the per-call AI policy.
    """
    if runtime_config is None:
        return None
    policy = narrowed_ai_policy(runtime_config.ai_policy)
    if worker_backend_kind(runtime_paths) is WorkerBackendKind.DOCKER or scratch_workers_enabled(runtime_paths):
        return {"ai_policy": policy.model_dump(mode="json", exclude_unset=True)} if policy is not None else None
    if policy is not runtime_config.ai_policy:
        runtime_config = runtime_config.model_copy(update={"ai_policy": policy})
    return worker_config_snapshot(runtime_config, include_ai_policy=True)


def lease_worker_manager(runtime_paths: RuntimePaths, proxy_config: SandboxProxyConfig) -> PrimaryWorkerManagerLease:
    """Borrow the primary worker manager for one request under these proxy settings."""
    return lease_primary_worker_manager(
        runtime_paths,
        proxy_url=proxy_config.proxy_url,
        proxy_token=proxy_config.proxy_token,
    )


def _execution_env_payload(
    tool_name: str,
    *,
    runtime_paths: RuntimePaths,
    extra_env_passthrough: str | None = None,
) -> dict[str, str] | None:
    """Return explicit execution env only for tools that intentionally support it."""
    if tool_name not in EXECUTION_ENV_TOOL_NAMES:
        return None
    return build_execution_tool_env(
        tool_name,
        runtime_paths,
        extra_env_passthrough=extra_env_passthrough,
        shell_process_env=runtime_paths.process_env,
    )


def save_attachment_to_worker(
    *,
    runtime_paths: RuntimePaths,
    runtime_config: Config | None,
    worker_target: ResolvedWorkerTarget | None,
    workspace_root: Path | None,
    attachment_id: str,
    mindroom_output_path: str,
    payload_bytes: bytes,
    sandbox_required: bool = False,
    expected_sandbox: WorkerSandboxConfig | None = None,
) -> WorkerAttachmentSaveReceipt:
    """Write attachment bytes into the calling agent's workspace in the worker that serves it."""
    byte_limit = inline_attachment_byte_limit(runtime_paths)
    byte_count = len(payload_bytes)
    if byte_count > byte_limit:
        msg = (
            f"Attachment {attachment_id} exceeds inline save-to-disk size limit "
            f"({byte_count} bytes > {byte_limit} bytes)."
        )
        raise RuntimeError(msg)
    required_placement = None
    if sandbox_required or expected_sandbox is not None:
        required_placement = _resolve_call_placement(
            worker_target,
            sandbox_required=sandbox_required,
            expected_sandbox=expected_sandbox,
        )

    proxy_config = sandbox_proxy_config(runtime_paths)
    with lease_worker_manager(runtime_paths, proxy_config) as worker_manager:
        route, worker_handle, _ = _worker_route_with_sandbox(
            runtime_paths=runtime_paths,
            runtime_config=runtime_config,
            tool_name="attachments",
            function_name="attachment",
            worker_target=worker_target,
            worker_manager=worker_manager,
            base_dir=str(workspace_root) if workspace_root is not None else None,
            placement=required_placement or _resolve_call_placement(worker_target),
        )
        sha256 = hashlib.sha256(payload_bytes).hexdigest()
        response = post_worker_proxy_request(
            config=worker_proxy_client_config(proxy_config, runtime_paths),
            request=SaveAttachmentRequest(
                **dict(route),
                attachment_id=attachment_id,
                mindroom_output_path=mindroom_output_path,
                bytes_b64=base64.b64encode(payload_bytes).decode("ascii"),
                sha256=sha256,
                size_bytes=byte_count,
            ),
            response_model=SaveAttachmentResponse,
            worker_handle=worker_handle,
            worker_manager=worker_manager,
            worker_operation="save-attachment",
            failure="Sandbox attachment save failed.",
            client_factory=httpx.Client,
        )
        receipt = _validate_attachment_save_receipt(
            response,
            requested_path=mindroom_output_path,
            byte_count=byte_count,
            sha256=sha256,
        )
        if isinstance(receipt, str):
            record_proxy_response_failure_for_worker(
                worker_handle=worker_handle,
                worker_manager=worker_manager,
                error=receipt,
                failure_kind=None,
            )
            raise RuntimeError(receipt)  # noqa: TRY004
        if worker_handle is not None:
            worker_manager.touch_worker(worker_handle.worker_key)
        return receipt


def view_file_from_worker(
    *,
    runtime_paths: RuntimePaths,
    runtime_config: Config | None,
    worker_target: ResolvedWorkerTarget | None,
    workspace_root: Path | None,
    path: str,
    sandbox_required: bool = False,
    expected_sandbox: WorkerSandboxConfig | None = None,
) -> ToolValue:
    """View one file in the selected worker, for an agent whose workspace tools run in a worker."""
    required_placement = None
    if sandbox_required or expected_sandbox is not None:
        required_placement = _resolve_call_placement(
            worker_target,
            sandbox_required=sandbox_required,
            expected_sandbox=expected_sandbox,
        )
    proxy_config = sandbox_proxy_config(runtime_paths)
    with lease_worker_manager(runtime_paths, proxy_config) as worker_manager:
        route, worker_handle, _ = _worker_route_with_sandbox(
            runtime_paths=runtime_paths,
            runtime_config=runtime_config,
            tool_name="attachments",
            function_name="view_file",
            worker_target=worker_target,
            worker_manager=worker_manager,
            base_dir=str(workspace_root) if workspace_root is not None else None,
            placement=required_placement or _resolve_call_placement(worker_target),
        )
        if workspace_root is not None:
            # Translate the mount spelling only; resolve and authorize the path inside the worker.
            with suppress(ValueError):
                path = Path(path).relative_to(workspace_root).as_posix()

        response = post_worker_proxy_request(
            config=worker_proxy_client_config(proxy_config, runtime_paths),
            request=ViewFileRequest(**dict(route), path=path),
            response_model=ViewFileResponse,
            worker_handle=worker_handle,
            worker_manager=worker_manager,
            worker_operation="view-file",
            failure="Sandbox file view failed.",
            client_factory=httpx.Client,
        )
        try:
            result = decode_media_result(response.result)
        except ValueError as exc:
            record_proxy_response_failure_for_worker(
                worker_handle=worker_handle,
                worker_manager=worker_manager,
                error=str(exc),
                failure_kind=None,
            )
            raise
        if not isinstance(result, ToolValue):
            msg = "Sandbox view-file returned a non-media result."
            record_proxy_response_failure_for_worker(
                worker_handle=worker_handle,
                worker_manager=worker_manager,
                error=msg,
                failure_kind=None,
            )
            raise TypeError(msg)
        if worker_handle is not None:
            worker_manager.touch_worker(worker_handle.worker_key)
        return result


def _format_worker_progress(progress: WorkerReadyProgress, *, worker_name: str | None) -> str | None:
    """Format one worker warmup milestone for a CLI call receipt."""
    target = f"worker {worker_name}" if worker_name else "worker"
    if progress.phase == "cold_start":
        return f"starting {target}..."
    if progress.phase == "waiting":
        return f"starting {target}... ({max(1, int(progress.elapsed_seconds))}s)"
    if progress.phase == "preparing":
        return f"{target}: preparing ({max(1, int(progress.elapsed_seconds))}s)"
    if progress.phase == "ready":
        return f"{target} ready ({max(1, int(progress.elapsed_seconds))}s)"
    return None


def _make_progress_sink(
    pump: WorkerProgressPump | None,
    *,
    reply_timing: ReplyTimingBinding | None,
    tool_name: str,
    function_name: str,
    call_progress: Callable[[str], None] | None = None,
    worker_name: str | None = None,
) -> ProgressSink:
    def sink(progress: WorkerReadyProgress) -> None:
        if reply_timing is not None and progress.phase in {"ready", "failed"}:
            reply_timing.note_worker_wait(progress.elapsed_seconds)
        if call_progress is not None:
            message = _format_worker_progress(progress, worker_name=worker_name)
            if message is not None:
                call_progress(message)
        if pump is None or pump.shutdown.is_set() or pump.loop.is_closed():
            return
        event = WorkerProgressEvent(
            tool_name=tool_name,
            function_name=function_name,
            progress=progress,
        )
        with suppress(RuntimeError):
            pump.loop.call_soon_threadsafe(pump.queue.put_nowait, event)

    return sink


def _worker_argument_value(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_worker_argument_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _worker_argument_value(item) for key, item in value.items()}
    msg = f"Unsupported worker argument type: {type(value).__name__}"
    raise TypeError(msg)


def _authored_arguments(kwargs: dict[str, object]) -> dict[str, object]:
    """Return a call's keyword arguments without ``mindroom_output_path``, which its function's own signature lacks."""
    return {name: value for name, value in kwargs.items() if name != OUTPUT_PATH_ARGUMENT}


def _worker_call_arguments(
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> tuple[list[object], dict[str, object]]:
    """Serialize execution arguments, without any placement selectors."""
    return [_worker_argument_value(arg) for arg in args], cast("dict[str, object]", _worker_argument_value(kwargs))


def _reject_sandbox_output_path(
    *,
    has_output_path: bool,
    sandbox: WorkerSandboxConfig | None,
) -> None:
    if not has_output_path or sandbox is None:
        return
    msg = (
        "mindroom_output_path is not supported in a sandboxed worker; "
        "write to a file inside mount_dir or capture stdout directly."
    )
    raise NamedWorkerError(msg)


def _sandbox_agent_workspace_output_path(saved_path: str, mount_dir: str) -> str:
    """Rewrite one runner-saved relative output path from ``mount_dir``-relative to agent-workspace-relative."""
    normalized = saved_path.removeprefix("./")
    if not normalized or Path(normalized).is_absolute():
        return saved_path
    return f"{mount_dir}/{normalized}"


def _format_named_worker_result(
    result: object,
    *,
    header: str,
    admitted_sandbox: WorkerSandboxConfig | None,
) -> object:
    """Prepend the named-worker header and rewrite sandboxed saved-output paths."""
    if isinstance(result, str) or (isinstance(result, ToolOutcome) and result.saved_output is None):
        content = result if isinstance(result, str) else result.content
        shown = f"{header}\n{content}"
        if isinstance(content, ToolReceiptText):
            shown = ToolReceiptText(shown)
        return shown if isinstance(result, str) else replace(result, content=shown)
    if isinstance(result, ToolOutcome):
        updated = _format_named_worker_result(result.saved_output, header=header, admitted_sandbox=admitted_sandbox)
        return (
            replace(result, content=str(updated), saved_output=updated)
            if isinstance(updated, dict) and updated is not result.saved_output
            else result
        )
    # The runner can save its shell result before it gets here. The preview has the same exit line,
    # and a sandboxed mount_dir saves relative to that mount rather than the agent workspace root.
    if (
        not isinstance(result, dict)
        or not isinstance(saved := result.get("mindroom_tool_output"), dict)
        or saved.get("status") != "saved_to_file"
    ):
        return result
    updated_saved = dict(saved)
    if isinstance(preview := saved.get("preview"), str):
        updated_saved["preview"] = f"{header}\n{preview}"
    else:
        updated_saved["worker"] = header
    mount_dir = admitted_sandbox.mount_dir if admitted_sandbox is not None else None
    if mount_dir is not None and isinstance(saved_path := saved.get("path"), str):
        updated_saved["path"] = _sandbox_agent_workspace_output_path(saved_path, mount_dir)
    return {**result, "mindroom_tool_output": updated_saved}


def _build_execute_request(
    stand_ins: WorkerStandIns,
    *,
    worker_manager: WorkerBackend,
    function_name: str,
    wire_args: list[object],
    wire_kwargs: dict[str, object],
    progress_sink: ProgressSink | None = None,
    start: bool = True,
    include_execution_env: bool = True,
    named: NamedWorkerCall | None = None,
    required_placement: WorkerPlacement | None = None,
) -> tuple[ExecuteRequest, WorkerHandle | None, WorkerSandboxConfig | None]:
    """Build one call that ``stand_ins`` sends, unsent, and return it with its worker handle and admitted sandbox.

    That worker starts unless ``start`` is False, and is the worker ``named`` asks for, as ``worker_route`` describes.
    If supplied, ``required_placement`` was already checked against ``stand_ins``'s sandbox requirements.
    """
    runtime_paths = stand_ins.runtime_paths
    tool_name = stand_ins.tool_name
    worker_target = stand_ins.worker_target
    runtime_config = stand_ins.runtime_config
    # The tool's workspace travels as the request's workspace, which the worker confines before acting in it.
    has_output_path = normalize_output_path_argument(wire_kwargs.get(OUTPUT_PATH_ARGUMENT)) is not None
    auxiliary_scratch = named is not None and named.auxiliary_scratch
    placement = (
        required_placement
        if required_placement is not None
        else (None if auxiliary_scratch else stand_ins._resolve_placement())
    )
    pre_route_sandbox = placement.sandbox if placement is not None else None
    if pre_route_sandbox is None and named is not None:
        normal_key = worker_target.worker_key or normal_worker_key(worker_target) if worker_target is not None else None
        pre_route_sandbox = named.locked_sandbox(normal_key)
    _reject_sandbox_output_path(
        has_output_path=has_output_path,
        sandbox=pre_route_sandbox,
    )
    init_overrides = dict(stand_ins.tool_init_overrides or {})
    base_dir = init_overrides.pop("base_dir", None)
    route, worker_handle, admitted_sandbox = _worker_route_with_sandbox(
        runtime_paths=runtime_paths,
        runtime_config=runtime_config,
        tool_name=tool_name,
        function_name=function_name,
        worker_target=worker_target,
        worker_manager=worker_manager,
        base_dir=str(base_dir) if base_dir is not None else None,
        progress_sink=progress_sink,
        start=start,
        named=named,
        placement=placement,
    )
    _reject_sandbox_output_path(has_output_path=has_output_path, sandbox=admitted_sandbox)
    sandboxed = admitted_sandbox is not None
    config_overrides = dict(stand_ins.tool_config_overrides or {})
    strip_primary_shell_settings(tool_name, config_overrides)
    strip_primary_shell_settings(tool_name, init_overrides)
    if sandboxed:
        call_environment = ToolEnvironment()
        execution_env: dict[str, str] = {}
        extra_env_passthrough = None
        for overrides in (config_overrides, init_overrides):
            overrides.pop("extra_env_passthrough", None)
            if auxiliary_scratch or scratch_workers_enabled(runtime_paths):
                overrides.pop("shell_path_prepend", None)
    else:
        # A shell call's own environment, plugin hooks' changes and a response's CLI grant, travels with each command;
        # the runner passes a variable on only when told to, so the call's pass-through patterns join the configured ones.
        call_environment = (
            current_tool_environment() if tool_name == "shell" and include_execution_env else ToolEnvironment()
        )
        execution_env = (
            call_environment.applied(stand_ins.execution_env or {}, runtime_paths.process_env)
            if include_execution_env
            else {}
        )
        extra_env_passthrough = (
            ",".join(filter(None, (stand_ins.extra_env_passthrough, *call_environment.pass_through))) or None
        )
        agent_name = worker_target.routing_agent_name if worker_target is not None else None
        # Only an agent that opted into Agent Keys gets the broker env; a call without a configured agent never does.
        if (
            include_execution_env
            and tool_name in EXECUTION_ENV_TOOL_NAMES
            and egress_broker_enabled(runtime_paths)
            and runtime_config is not None
            and agent_name is not None
            and egress_agent_scope(runtime_config, agent_name, runtime_paths) is not None
        ):
            # Deferred: the broker loads h11 and its TLS stack, which the slim tool registry must not import.
            from mindroom.egress_broker.service import execution_env_for_worker  # noqa: PLC0415

            execution_env = {
                **execution_env,
                **execution_env_for_worker(
                    runtime_paths,
                    config=runtime_config,
                    worker_target=worker_target,
                    call_env=execution_env,
                ),
            }
    if tool_name == "shell" and execution_env:
        # Call passthrough can restore the primary venv; ambient UV_ACTIVE is already filtered.
        # The worker may still supply VIRTUAL_ENV for an explicit UV_ACTIVE override.
        execution_env = scrub_active_service_venv_env(execution_env, require_venv_for_uv_active=False)
    request = ExecuteRequest(
        **dict(route),
        tool_name=tool_name,
        function_name=function_name,
        args=wire_args,
        kwargs=wire_kwargs,
        tool_config_overrides=cast("dict[str, Any]", to_json_compatible(config_overrides)),
        tool_init_overrides=cast("dict[str, Any]", to_json_compatible(init_overrides)),
        execution_env=execution_env,
        # The call's set and removed names apply over the worker's own environment and workspace script too,
        # except where the worker's own composition changes them; a set name takes its value from execution_env.
        environment=CallEnvironment(
            set_names=sorted(
                name
                for name, value in call_environment.values.items()
                if value is not None and name in execution_env and name not in KUBERNETES_POD_LIMIT_ENV_NAMES
            ),
            unset_names=sorted(call_environment.removed),
            path_prepend=list(scrub_active_service_venv_path_prepends(call_environment.path_prepend)),
        ),
        extra_env_passthrough=extra_env_passthrough,
        sandbox=sandboxed,
        named_shell=(
            None if named is None else "read_only" if admitted_sandbox and admitted_sandbox.mount_read_only else "named"
        ),
    )
    return request, worker_handle, admitted_sandbox


@contextmanager
def _forward_worker_metadata() -> Iterator[dict[str, object]]:
    """Capture the worker exchange's facts and forward them to a structured caller."""
    metadata: dict[str, object] = {}
    try:
        with structured_tool_result() as metadata:
            yield metadata
    finally:
        for key in ("worker_wait_ms", "sandbox"):
            metadata.pop(key, None)
        report_tool_metadata(**metadata)


def _prepare_command_files(
    files: WorkerFileSelection,
    *,
    allow_write: bool,
    authorize: Callable[[], None],
    cancellation: WorkerCallCancellation | None,
) -> tuple[WorkerFileRequest, Callable[[WorkerFileBatch], None]]:
    context = get_tool_runtime_context()
    if context is None or (files.outputs and (not allow_write or context.turn_restrictions.denies_all)):
        msg = (
            "Explicit worker files require an authorized agent workspace with permission for the requested operations."
        )
        raise NamedWorkerError(msg)
    try:
        authorize()
        live = replace(context, config=context.current_config)
        root = live.agent_workspace_root(create=bool(files.outputs and not files.inputs))
        with command_workspace(root) as workspace:
            info = os.fstat(workspace)
            require_new_files(workspace, files.outputs)
            batch = encode_workspace_files(workspace, files.inputs)
    except (OSError, ValueError) as exc:
        message = (
            str(exc) if not isinstance(exc, OSError) else "Cannot open the authorized workspace or transfer paths."
        )
        raise NamedWorkerError(message) from exc

    def deliver(returned: WorkerFileBatch) -> None:
        data = returned.decode()
        if data.keys() != set(files.outputs):
            msg = "Worker returned a different file set than requested."
            raise ValueError(msg)
        if not data:
            return
        try:
            authorize()
        except NamedWorkerError as exc:
            # The command already ran; refusal now is a delivery failure, not a dispatch refusal.
            raise ValueError(str(exc)) from exc
        live = replace(context, config=context.current_config)
        with command_workspace(live.agent_workspace_root()) as workspace:
            current = os.fstat(workspace)
            if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
                msg = "The authorized workspace changed while the command ran."
                raise ValueError(msg)
            require_new_files(workspace, files.outputs)
            if cancellation is not None and cancellation.cancelled:
                raise asyncio.CancelledError
            publish_workspace_files(workspace, {path: data[path] for path in files.outputs})

    return WorkerFileRequest(inputs=batch, outputs=files.outputs), deliver


def _call_proxy_sync(  # noqa: C901, PLR0912, PLR0915 - one worker lease owns execution, including file delivery
    *,
    stand_ins: WorkerStandIns,
    function_name: str,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    cancellation: WorkerCallCancellation | None = None,
    named: NamedWorkerCall | None = None,
    required_placement: WorkerPlacement | None = None,
    files: WorkerFileSelection | None = None,
    pass_env: object = None,
) -> object:
    runtime_paths = stand_ins.runtime_paths
    tool_name = stand_ins.tool_name
    # A call for a worker that fails before it is sent never started, which a caller that stores results reads.
    report_tool_metadata(not_started=True)
    if required_placement is None and stand_ins._requires_sandbox:
        required_placement = stand_ins._resolve_placement()
    auxiliary_scratch = named is not None and named.auxiliary_scratch
    proxy_config = sandbox_proxy_config(runtime_paths)
    if auxiliary_scratch:
        proxy_config = replace(proxy_config, proxy_url=None, proxy_token=None)
    authorize_named_shell = functools.partial(
        _check_live_named_shell,
        stand_ins,
        auxiliary_scratch=auxiliary_scratch,
        require_grant=files is not None or bool(pass_env),
    )
    if named is not None and files is None:
        authorize_named_shell()
    transfer, deliver = (
        _prepare_command_files(
            files,
            allow_write=stand_ins.allow_worker_file_output,
            authorize=authorize_named_shell,
            cancellation=cancellation,
        )
        if files is not None
        else (None, None)
    )
    env = _named_shell_env(stand_ins, pass_env)
    wire_args, wire_kwargs = _worker_call_arguments(args, kwargs)
    # A streamed reply shows the worker's warmup; a streamed or collected reply keeps how long the call waited for it.
    pump = get_worker_progress_pump()
    reply_timing = reply_timing_binding()
    call_progress = get_call_progress_sink()
    progress_sink = (
        _make_progress_sink(
            pump,
            reply_timing=reply_timing,
            tool_name=tool_name,
            function_name=function_name,
            call_progress=call_progress,
            worker_name=named.name if named is not None else None,
        )
        if pump is not None or reply_timing is not None or call_progress is not None
        else None
    )
    structured = structured_result_requested()
    lease = (
        lease_primary_worker_manager(runtime_paths, proxy_url=None, proxy_token=None, auxiliary_scratch=True)
        if auxiliary_scratch
        else lease_worker_manager(runtime_paths, proxy_config)
    )
    with lease as worker_manager:
        started_at = monotonic() if structured else None
        try:
            request, worker_handle, admitted_sandbox = _build_execute_request(
                stand_ins,
                worker_manager=worker_manager,
                function_name=function_name,
                wire_args=wire_args,
                wire_kwargs=wire_kwargs,
                progress_sink=progress_sink,
                named=named,
                required_placement=required_placement,
            )
        finally:
            if started_at is not None and (wait_ms := round((monotonic() - started_at) * 1000)) >= 1000:
                report_tool_metadata(worker_wait_ms=wait_ms)
        if named is not None:
            authorize_named_shell()
        if transfer is not None:
            assert admitted_sandbox == WorkerSandboxConfig()
            request = request.model_copy(update={"files": transfer})
        if env:
            assert admitted_sandbox == WorkerSandboxConfig()
            request = request.model_copy(update={"scratch_exports": env})
        if request.sandbox:
            report_tool_metadata(sandbox=True)
        # A CLI call that asked for its command's raw output (`workers run`) gets it as frames while it runs.
        stream = get_call_output_stream() if tool_name == "shell" else None
        shell_scope = (
            current_shell_background_scope()
            if (tool_name, function_name) == ("shell", "run_shell_command") and stream is None and transfer is None
            else None
        )
        header = None
        on_frame = None
        pending_exit: dict[str, object] | None = None
        if stream is not None:
            request = request.model_copy(update={"stream_io": True})

            def on_frame(frame: dict[str, object]) -> None:
                nonlocal header, pending_exit
                if (
                    transfer is not None
                    and frame.get("t") == "exit"
                    and frame.get("code") == 0
                    and not frame.get("timed_out")
                ):
                    pending_exit = frame
                    stream.note_exit()
                    return
                if frame.get("t") == "started":
                    # The frame that says the command runs also says whether its worker is a new start, as the
                    # result does; asked only now, so a call that fails before its command runs does not use it up.
                    header = named.header(worker_handle) if named is not None and worker_handle is not None else None
                    frame = {**frame, "header": header}
                stream.put(frame)

        scrape_budget = trafilatura_request_budget_seconds(tool_name, function_name, args=wire_args, kwargs=wire_kwargs)
        named_transfer = named is not None and transfer is not None
        with _forward_worker_metadata() if structured or named_transfer else nullcontext() as metadata:
            result = execute_worker_proxy_request(
                config=worker_proxy_client_config(
                    proxy_config,
                    runtime_paths,
                    request_budget_seconds=max(
                        shell_request_budget_seconds(
                            tool_name,
                            function_name,
                            wire_kwargs,
                            auto_background=shell_scope is not None,
                        ),
                        browser_request_budget_seconds(tool_name, function_name),
                        scrape_budget,
                    ),
                ),
                request=request,
                credentials_manager=None if request.sandbox else stand_ins.credentials_manager,
                worker_target=stand_ins.worker_target,
                worker_handle=worker_handle,
                worker_manager=worker_manager,
                client_factory=httpx.Client,
                # Leased tool settings come from the primary stores the dashboard saves them to.
                primary_built_service=functools.partial(
                    primary_owns_tool_settings,
                    tools=stand_ins.tools,
                    runtime_paths=runtime_paths,
                ),
                worker_grantable_credentials=(
                    None
                    if request.sandbox
                    else (
                        stand_ins.runtime_config.get_worker_grantable_credentials()
                        if stand_ins.runtime_config is not None
                        else None
                    )
                ),
                cancellation=cancellation,
                stream=stream,
                on_frame=on_frame,
                shell_scope=shell_scope,
                on_files=deliver,
            )
        if (
            named_transfer
            and metadata is not None
            and metadata.get("not_started") is True
            and isinstance(result, ToolOutcome)
            and result.is_error
        ):
            # Keep the result on the policy path without consuming the worker's first-start header.
            note_call_refusal()
            return result
        if (
            stream is not None
            and pending_exit is not None
            and not (isinstance(result, ToolOutcome) and result.is_error)
        ):
            stream.put(pending_exit)
        # Deferred: it loads the attachment store and the provider registry, which the slim tool registry must not.
        from mindroom.tool_system.media_attachments import finalize_tool_media  # noqa: PLC0415

        if isinstance(result, ToolValue):
            if any(result.media()):
                result = finalize_tool_media(result)
        elif tool_name == "browser_mcp" or is_media_result_envelope(result):
            decoded = decode_media_result(result)
            return finalize_tool_media(decoded) if isinstance(decoded, ToolValue) else decoded
        if named is not None and worker_handle is not None and not structured:
            return _format_named_worker_result(
                result,
                header=header or named.header(worker_handle),
                admitted_sandbox=admitted_sandbox,
            )
        return result


def _dispatch_proxy_sync(
    stand_ins: WorkerStandIns,
    function_name: str,
    local: Callable[..., object],
    args: tuple[object, ...],
    kwargs: dict[str, object],
    cancellation: WorkerCallCancellation,
    required_placement: WorkerPlacement | None,
) -> object:
    """Resolve placement after the executor queue, in the calling reply's context."""
    if stand_ins.tool_name == "shell":
        try:
            arguments = _bind_call(local, args, kwargs)
        except TypeError as exc:
            if function_name != "run_worker_command":
                raise
            msg = f"Invalid shell arguments: {exc}"
            raise NamedWorkerError(msg) from exc
        if function_name == "run_worker_command":
            try:
                selection = WorkerFileSelection.model_validate(
                    {
                        key: arguments[key]
                        for key in ("inputs", "outputs")
                        if key in arguments and arguments[key] is not None
                    },
                )
            except ValueError:
                msg = (
                    "Invalid transfer paths; use up to eight distinct relative file paths per direction "
                    "(inputs may be hidden; outputs may not)."
                )
                raise NamedWorkerError(msg) from None
            return _dispatch_named_shell_sync(
                stand_ins,
                arguments | kwargs,
                cancellation,
                required_placement=required_placement,
                files=selection if selection.inputs or selection.outputs else None,
            )
    return _call_proxy_sync(
        stand_ins=stand_ins,
        function_name=function_name,
        args=args,
        kwargs=kwargs,
        cancellation=cancellation,
        required_placement=required_placement,
    )


_SHELL_EXECUTION_ARGUMENTS = frozenset({"args", "workdir", "tail", "kill_after", OUTPUT_PATH_ARGUMENT})
_SCRIPT_PLACEMENT_ARGUMENTS = frozenset({"worker", "resource_profile", "sandbox", "mount_dir", "mount_read_only"})


def _named_shell_env(stand_ins: WorkerStandIns, names: object) -> dict[str, str]:
    if names is None or names == []:
        return {}
    if not isinstance(names, list) or not all(
        isinstance(name, str) and re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", name) for name in names
    ):
        msg = "pass_env must be a list of shell variable names."
        raise NamedWorkerError(msg)
    primary = stand_ins.primary_placement() if stand_ins.primary_placement is not None else None
    if not isinstance(primary, SupportsPrimaryShellEnvironment) or not (
        auxiliary_scratch_selected(stand_ins.runtime_paths) or scratch_workers_enabled(stand_ins.runtime_paths)
    ):
        msg = "Passing environment variables requires a trusted local shell and an empty scratch worker."
        raise NamedWorkerError(msg)
    source = current_worker_env()
    if source is None:
        source = primary.primary_shell_environment()
    for name in names:
        if name not in source:
            msg = f"Shell environment variable {name!r} is not set."
            raise NamedWorkerError(msg)
    return {name: source[name] for name in names}


def _dispatch_named_shell_sync(
    stand_ins: WorkerStandIns,
    arguments: dict[str, object],
    cancellation: WorkerCallCancellation,
    *,
    required_placement: WorkerPlacement | None = None,
    files: WorkerFileSelection | None = None,
) -> object:
    stand_ins, named = _resolve_named_shell_dispatch(
        stand_ins,
        arguments,
        isolated=files is not None or bool(arguments.get("pass_env")),
    )
    return _call_proxy_sync(
        stand_ins=stand_ins,
        function_name="run_shell_command",
        args=(),
        kwargs={key: value for key, value in arguments.items() if key in _SHELL_EXECUTION_ARGUMENTS},
        cancellation=cancellation,
        named=named,
        required_placement=required_placement,
        files=files,
        pass_env=arguments.get("pass_env"),
    )


def _check_live_named_shell(stand_ins: WorkerStandIns, *, auxiliary_scratch: bool, require_grant: bool) -> None:
    """Recheck live routing and grants; transfers and auxiliary scratch cannot proceed without an exact grant."""
    if auxiliary_scratch:
        _live_auxiliary_shell(stand_ins)
    else:
        config = live_runtime_config() or stand_ins.runtime_config
        agent_name = stand_ins.worker_target.routing_agent_name if stand_ins.worker_target is not None else None
        paths = stand_ins.runtime_paths
        routed = (
            config is not None
            and agent_name in config.agents
            and tool_placement(paths, stand_ins.tools).runs_in_worker(
                "shell",
                config.resolve_agent(agent_name).tools.worker_tools,
            )
        )
        if refusal := named_shell_refusal(agent_name, config, paths, routed=routed):
            raise NamedWorkerError(refusal)
    _check_named_shell_authority(require_live=auxiliary_scratch or require_grant)


def _live_auxiliary_shell(stand_ins: WorkerStandIns) -> tuple[ToolExecutionIdentity, Config]:
    runtime = get_tool_runtime_context() or get_detached_requester_context()
    identity = current_execution_identity()
    config = live_runtime_config()
    primary = stand_ins.primary_placement() if stand_ins.primary_placement is not None else None
    if identity is not None and (
        refusal := named_shell_refusal(
            identity.agent_name,
            config,
            stand_ins.runtime_paths,
            routed=False,
            identity=identity,
        )
    ):
        raise NamedWorkerError(refusal)
    if (
        runtime is None
        or runtime.runtime_paths != stand_ins.runtime_paths
        or config is None
        or identity is None
        or stand_ins.worker_target is None
        or identity.agent_name != stand_ins.worker_target.routing_agent_name
        or primary is None
        or not primary.runs_on_primary("run_shell_command", {})
    ):
        msg = "Auxiliary scratch requires a live run with a trusted local shell."
        raise NamedWorkerError(msg)
    return identity, config


def _check_named_shell_authority(*, require_live: bool) -> None:
    # Deferred as the tool hook bridge is below: do not eagerly load the tool job runtime.
    from mindroom.tool_jobs.execution_authority import check_current_execution_authority  # noqa: PLC0415

    call = current_tool_call()
    reauthorize = call.context.reauthorize if call is not None else None
    check_current_execution_authority(require_live=require_live and reauthorize is None)
    if reauthorize is not None:
        reauthorize()


def _resolve_named_shell_dispatch(
    stand_ins: WorkerStandIns,
    arguments: dict[str, object],
    *,
    isolated: bool,
) -> tuple[WorkerStandIns, NamedWorkerCall]:
    """Resolve the named worker and its routing from a single live run snapshot before provisioning."""
    name = arguments.get("worker")
    if name is None:
        msg = "run_worker_command requires a worker name."
        raise NamedWorkerError(msg)
    worker_target = stand_ins.worker_target
    runtime_paths = stand_ins.runtime_paths
    auxiliary_scratch = auxiliary_scratch_selected(runtime_paths)
    context = get_tool_runtime_context()
    if auxiliary_scratch:
        identity, config = _live_auxiliary_shell(stand_ins)
    else:
        # A retained toolkit can outlive its agent's named worker grant.
        config = live_runtime_config() or stand_ins.runtime_config
    call = current_tool_call()
    if call is not None and call.context.approved_worker_digest is not None and call.context.worker_approval_options:
        inherited = {
            key: value for key, value in call.context.worker_approval_options.items() if arguments.get(key) is None
        }
        arguments = arguments | inherited
    named = named_worker_call(
        name,
        arguments.get("resource_profile"),
        sandbox=arguments.get("sandbox"),
        mount_dir=arguments.get("mount_dir"),
        mount_read_only=arguments.get("mount_read_only"),
        agent_name=worker_target.routing_agent_name if worker_target is not None else None,
        config=config,
        runtime_paths=runtime_paths,
        turn_id=context.turn_id if context is not None else call.context.run_id if auxiliary_scratch and call else None,
        auxiliary_scratch=auxiliary_scratch,
        environment=arguments.get("environment"),
        isolated=isolated,
    )

    if auxiliary_scratch:
        # Charge the live requester and agent, regardless of its ordinary worker scope.
        stand_ins = replace(
            stand_ins,
            runtime_config=config,
            worker_target=build_agent_toolkit_worker_target(
                "user_agent",
                identity.agent_name,
                is_private=False,
                execution_identity=identity,
                runtime_paths=runtime_paths,
            ),
        )
    if call is not None and (digest := call.context.approved_worker_digest) is not None:
        named = replace(
            named,
            check_approved_placement=functools.partial(
                require_worker_command_approval,
                digest,
                call.arguments,
                runtime_paths,
            ),
        )
    return stand_ins, named


def _worker_output_completion() -> AbstractAsyncContextManager[None]:
    """Ensure a completion owner even when a native call bypasses tool-job admission."""
    from mindroom.tool_system.tool_hooks import owned_sync_tool_completion  # noqa: PLC0415 - keep the registry slim

    return owned_sync_tool_completion(reuse_existing=True)


async def _run_in_worker_proxy_executor(
    call: Callable[[], object],
    *,
    cancellation_boundary: Callable[[], asyncio.Future[None] | None] | None = None,
) -> object:
    """Run one blocking worker proxy call outside asyncio's default executor."""
    # Deferred: the tool hook bridge loads OAuth and the job runtime, which the slim tool registry must not import.
    from mindroom.tool_system.tool_hooks import run_async_entrypoint_blocking_call  # noqa: PLC0415

    return await run_async_entrypoint_blocking_call(
        call,
        executor=WORKER_PROXY_CALL_EXECUTOR,
        cancellation_boundary=cancellation_boundary,
    )


def _bind_call(
    local: Callable[..., object],
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> dict[str, object]:
    try:
        return inspect.signature(local).bind(*args, **_authored_arguments(kwargs)).arguments
    except TypeError:
        report_tool_metadata(not_started=True)
        note_call_refusal()
        raise


@dataclass(frozen=True, eq=False)
class WorkerStandIns:
    """The stand-ins that send the calls of one toolkit, built to run in a worker, there, and what each call carries.

    Given a function's name and finished entrypoint, it returns the stand-in that sends that function's calls there.
    ``runtime_config`` is the config the toolkit was built from; each call carries the parts runners need from it.
    ``tools`` is the registry the toolkit was built from.
    """

    tool_name: str
    runtime_paths: RuntimePaths
    credentials_manager: CredentialsManager | None
    tools: ToolRegistry
    tool_config_overrides: dict[str, object] | None = None
    tool_init_overrides: dict[str, object] | None = None
    execution_env: dict[str, str] | None = None
    extra_env_passthrough: str | None = None
    worker_target: ResolvedWorkerTarget | None = None
    runtime_config: Config | None = None
    # The toolkit, when it keeps some calls here; weak, because the toolkit keeps its stand-ins as long as it lives.
    primary_placement: weakref.ref[SupportsPrimaryCallPlacement] | None = None
    sandbox_required: bool = False
    allow_worker_file_output: bool = True
    expected_sandbox: WorkerSandboxConfig | None = None

    @property
    def _requires_sandbox(self) -> bool:
        return self.sandbox_required or self.expected_sandbox is not None

    def _resolve_placement(self) -> WorkerPlacement | None:
        return _resolve_call_placement(
            self.worker_target,
            sandbox_required=self.sandbox_required,
            expected_sandbox=self.expected_sandbox,
        )

    def _forbid_primary_if_sandboxed(self) -> None:
        if self._requires_sandbox or (
            (placement := self._resolve_placement()) is not None and placement.sandbox is not None
        ):
            report_tool_metadata(not_started=True)
            msg = "Sandboxed subagent cannot execute tool calls on the primary."
            raise RuntimeError(msg)

    async def run_placed_shell(self, **arguments: object) -> object:
        """Lower a script shell plan after the broker checks its live and persisted shell grant."""
        if (
            self.tool_name != "shell"
            or "args" not in arguments
            or arguments.keys() - _SCRIPT_PLACEMENT_ARGUMENTS - _SHELL_EXECUTION_ARGUMENTS
        ):
            report_tool_metadata(not_started=True)
            msg = "Invalid shell arguments for named placement."
            raise NamedWorkerError(msg)
        cancellation = WorkerCallCancellation()
        try:
            return await _run_in_worker_proxy_executor(
                functools.partial(_dispatch_named_shell_sync, self, arguments, cancellation),
            )
        except NamedWorkerError:
            report_tool_metadata(not_started=True)
            note_call_refusal()
            raise
        except asyncio.CancelledError:
            if cancellation.cancel():
                note_call_cancelled_never_ran()
            raise

    def __call__(self, function_name: str, local: Callable[..., object]) -> Callable[..., object]:
        """Return ``local``'s stand-in sending each call to the worker, except one its toolkit keeps here.

        ``local`` is the finished entrypoint: output files, then validation, then the function. A call goes to the
        worker with its arguments as sent, where the worker's own finished function handles and validates them; a call
        the toolkit (``primary_placement``, when it places calls) keeps here runs ``local``. A synchronous function
        keeps the completion ownership its own body has; an async one keeps prompt cancellation.
        """
        # The toolkit being adapted, which the stand-in keeps for as long as its function lives.
        placement = None if self.primary_placement is None else self.primary_placement()
        local_is_async = inspect.iscoroutinefunction(local)

        @functools.wraps(local)
        async def proxy_entrypoint(*args: object, **kwargs: object) -> object:
            arguments = _bind_call(local, args, kwargs) if placement is not None else {}
            if placement is not None and placement.runs_on_primary(function_name, arguments):
                self._forbid_primary_if_sandboxed()
                if local_is_async:
                    return await cast("Callable[..., Awaitable[object]]", local)(*args, **kwargs)
                return await run_sync_tool_entrypoint(functools.partial(local, *args, **kwargs))
            # Explicit sandbox requirements fail before interpreting named-worker arguments or offloading.
            required_placement = None
            if self._requires_sandbox:
                report_tool_metadata(not_started=True)
                required_placement = self._resolve_placement()
            named_shell = self.tool_name == "shell" and function_name == "run_worker_command"
            # Output publication can write after the runner settles, so its owner must retain the full call.
            publishes_outputs = named_shell and bool(kwargs.get("outputs"))
            separate_runner_completion = (
                local_is_async
                and named_shell
                and not publishes_outputs
                and auxiliary_scratch_selected(self.runtime_paths)
            )
            cancellation = WorkerCallCancellation(separate_runner_completion=separate_runner_completion)
            async with _worker_output_completion() if publishes_outputs else nullcontext():
                try:
                    call = functools.partial(
                        _dispatch_proxy_sync,
                        self,
                        function_name,
                        local,
                        args,
                        dict(kwargs),
                        cancellation,
                        required_placement,
                    )
                    if publishes_outputs or not local_is_async:
                        executor = WORKER_PROXY_CALL_EXECUTOR if publishes_outputs else None
                        return await run_sync_tool_entrypoint(call, executor=executor)
                    return await _run_in_worker_proxy_executor(
                        call,
                        cancellation_boundary=cancellation.runner_completion_after_cancel
                        if separate_runner_completion
                        else None,
                    )
                except NamedWorkerError:
                    report_tool_metadata(not_started=True)
                    note_call_refusal()
                    raise
                except asyncio.CancelledError:
                    # Fence dispatch and unblock a stream before joining the publisher on scope exit.
                    if cancellation.cancel():
                        note_call_cancelled_never_ran()
                    elif self.tool_name == "shell" and (stream := get_call_output_stream()) is not None:
                        stream.close()
                        # The exit of a streamed command says its stop took effect, which its caller's cancel reports.
                        with suppress(TimeoutError):
                            await asyncio.wait_for(stream.wait_for_exit(), STOP_CONFIRMATION_SECONDS)
                    raise

        return proxy_entrypoint


def worker_stand_ins(
    tool_name: str,
    toolkit: object,
    *,
    runtime_paths: RuntimePaths,
    credentials_manager: CredentialsManager | None,
    tool_config_overrides: dict[str, object] | None = None,
    tool_init_overrides: dict[str, object] | None = None,
    extra_env_passthrough: str | None = None,
    worker_target: ResolvedWorkerTarget | None = None,
    runtime_config: Config | None = None,
    tools: ToolRegistry,
    sandbox_required: bool = False,
    allow_worker_file_output: bool = True,
    expected_sandbox: WorkerSandboxConfig | None = None,
    honor_primary_placement: bool = True,
) -> WorkerStandIns:
    """Return the stand-ins that send the calls of ``toolkit``, built to run in a worker, there."""
    return WorkerStandIns(
        tool_name=tool_name,
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        tools=tools,
        tool_config_overrides=tool_config_overrides,
        tool_init_overrides=tool_init_overrides,
        execution_env=_execution_env_payload(
            tool_name,
            runtime_paths=runtime_paths,
            extra_env_passthrough=extra_env_passthrough,
        ),
        extra_env_passthrough=extra_env_passthrough,
        worker_target=worker_target,
        runtime_config=runtime_config,
        primary_placement=(
            weakref.ref(toolkit)
            if honor_primary_placement and isinstance(toolkit, SupportsPrimaryCallPlacement)
            else None
        ),
        allow_worker_file_output=allow_worker_file_output,
        sandbox_required=sandbox_required or expected_sandbox is not None,
        expected_sandbox=expected_sandbox,
    )


@dataclass(frozen=True)
class WorkerCall:
    """A call as its worker would receive it, unsent, and how to reach that worker's sandbox runner."""

    request: ExecuteRequest
    # The runner's API root, such as ``http://worker:8766/api/sandbox-runner``, under which it serves each operation.
    api_root: str
    headers: dict[str, str] = field(repr=False)
    handle: WorkerHandle | None = field(repr=False, compare=False)


def worker_call(
    stand_ins: WorkerStandIns,
    function_name: str,
    *,
    start: bool = True,
    include_execution_env: bool = True,
) -> WorkerCall | None:
    """Build the call of ``function_name`` that ``stand_ins`` would send, without sending it.

    The request carries no arguments, nor what sending adds: the job flag, the cancellation id, and a credential lease.
    Otherwise it is the request a sent call carries, for the worker that would serve it. That worker starts unless
    ``start`` is False; then a dedicated worker is only marked used, as ``worker_route`` describes, and the answer
    is None while it is not running. Worker-wide sessions omit the call environment and scoped broker credentials.
    """
    runtime_paths = stand_ins.runtime_paths
    proxy_config = sandbox_proxy_config(runtime_paths)
    with lease_worker_manager(runtime_paths, proxy_config) as worker_manager:
        request, worker_handle, _admitted_sandbox = _build_execute_request(
            stand_ins,
            worker_manager=worker_manager,
            function_name=function_name,
            wire_args=[],
            wire_kwargs={},
            start=start,
            include_execution_env=include_execution_env,
        )
    if worker_backend_kind(runtime_paths).dedicated and (worker_handle is None or worker_handle.status != "ready"):
        return None
    # Without a worker of its own, the call goes to the shared runner, whose URL its route has already required.
    api_root = (
        worker_api_root(worker_handle)
        if worker_handle is not None
        else normalize_sandbox_runner_api_root(proxy_config.proxy_url or "")
    )
    headers = worker_request_headers(worker_handle, config=worker_proxy_client_config(proxy_config, runtime_paths))
    return WorkerCall(request, api_root, headers, worker_handle)


__all__ = [
    "INLINE_ATTACHMENT_BYTES_ENV",
    "WorkerAttachmentSaveReceipt",
    "WorkerCall",
    "WorkerStandIns",
    "decode_attachment_save_bytes",
    "inline_attachment_byte_limit",
    "lease_worker_manager",
    "runner_config_snapshot",
    "save_attachment_to_worker",
    "view_file_from_worker",
    "worker_call",
    "worker_proxy_client_config",
    "worker_route",
    "worker_stand_ins",
]
