"""Generic worker-routing primitives for tool execution."""

from __future__ import annotations

import hashlib
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, get_args
from urllib.parse import quote

from mindroom.constants import AGENT_NAME_PATTERN, DEFAULT_WORKER_STORAGE_SUBPATH_PREFIX, normalize_worker_dir_part
from mindroom.workers.models import SCRIPT_RESOURCE_PROFILE_NAMES, WorkerSandboxConfig
from mindroom.workers.placements import DedicatedWorkerPlacement, ThreadWorkerPlacement, WorkerPlacement

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from mindroom.agent_policy import ResolvedAgentPolicy
    from mindroom.constants import RuntimePaths

__all__ = [
    "SHARED_DIRECTORIES_DIRNAME",
    "WORKER_CREDENTIALS_DIRNAME",
    "WORKER_SHARED_CREDENTIALS_DIRNAME",
    "ExecutionChannel",
    "ResolvedWorkerKeyScope",
    "ResolvedWorkerTarget",
    "SerializedToolExecutionIdentity",
    "ToolExecutionIdentity",
    "WorkerScope",
    "agent_scope_root_path",
    "agent_workspace_relative_path",
    "agent_workspace_root_path",
    "bind_detached_execution_identity",
    "build_agent_toolkit_worker_target",
    "build_requester_execution_identity",
    "build_tool_execution_identity",
    "build_worker_target_from_runtime_env",
    "detached_execution_identity",
    "dump_worker_target",
    "durable_conversation_scope",
    "execution_channel",
    "is_headless_session_id",
    "load_worker_target",
    "named_worker_key",
    "normal_worker_key",
    "normalize_worker_key_part",
    "parse_tool_execution_identity_payload",
    "pinned_worker_kind",
    "pinned_worker_state_scope_key",
    "placement_worker_key",
    "private_instance_scope_root_path",
    "private_instances_root_path",
    "private_root_name",
    "requires_explicit_private_agent_visibility",
    "resolve_agent_owned_path",
    "resolve_unscoped_worker_key",
    "resolve_worker_key",
    "resolve_worker_target",
    "resolved_worker_key_scope",
    "runtime_tenant_id",
    "serialize_tool_execution_identity",
    "shared_storage_root",
    "subagent_worker_key",
    "supports_tool_name_for_worker_scope",
    "thread_worker_key",
    "unsupported_shared_only_integration_message",
    "unsupported_shared_only_integration_names",
    "visible_workspace_roots",
    "worker_dir_name",
    "worker_id_for_key",
    "worker_key_agent_name",
    "worker_log_id",
    "worker_root_path",
    "worker_scope_allows_shared_only_integrations",
    "written_by_other_workers",
]

WorkerScope = Literal["shared", "user", "user_agent"]
ResolvedWorkerKeyScope = Literal["shared", "user", "user_agent", "unscoped"]
ExecutionChannel = Literal["matrix", "openai_compat", "headless", "mcp"]

_WORKER_DIRNAME_MAX_PREFIX_LENGTH = 80
_DEFAULT_WORKER_NAME_PREFIX = "mindroom-worker"
_DNS_LABEL_MAX_LENGTH = 63
_WORKER_ID_DIGEST_LENGTH = 24
_AGENT_WORKSPACE_DIRNAME = "workspace"
_PRIVATE_INSTANCE_ROOT_DIRNAME = "private_instances"
SHARED_DIRECTORIES_DIRNAME = "shared_directories"
WORKER_CREDENTIALS_DIRNAME = "credentials"
WORKER_SHARED_CREDENTIALS_DIRNAME = ".shared_credentials"
# Tools and dashboard integrations restricted to shared scope, with `spotify_oauth`, the credential service of the
# Spotify connection. MCP registry tools are supported on every scope: OAuth-backed servers follow the configured
# worker scope, and non-OAuth servers always execute through the shared server session without requester credentials.
_SHARED_ONLY_INTEGRATION_NAMES = frozenset({"spotify", "spotify_oauth", "homeassistant"})
# What a worker of its own is pinned to: one subagent, one name a reply's calls address, or one conversation thread.
_PinnedWorkerKind = Literal["subagent", "named", "thread"]
_PIN_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
_PIN_PATTERN = re.compile(rf"(?P<kind>{'|'.join(get_args(_PinnedWorkerKind))})=[0-9a-f]{{32}}")


@dataclass(frozen=True)
class ToolExecutionIdentity:
    """Serializable execution identity used for worker resolution."""

    channel: ExecutionChannel
    agent_name: str
    requester_id: str | None
    room_id: str | None
    thread_id: str | None
    resolved_thread_id: str | None
    session_id: str | None
    tenant_id: str | None = None
    account_id: str | None = None
    transport_agent_name: str | None = None

    @property
    def recipient(self) -> str:
        """The entity whose Matrix account answers this caller: its team transport, or the agent itself."""
        return self.transport_agent_name or self.agent_name


def execution_channel(identity: ToolExecutionIdentity | None) -> ExecutionChannel:
    """Return the channel, using the Matrix defaults for a build without an identity."""
    return identity.channel if identity is not None else "matrix"


def is_headless_session_id(value: object) -> bool:
    """Whether this is a durable headless conversation identifier."""
    return isinstance(value, str) and re.fullmatch(r"headless:[0-9a-f]{32}", value) is not None


def durable_conversation_scope(identity: ToolExecutionIdentity) -> str:
    """Key for the legacy durable owner column, never a room capability for a detached owner."""
    if identity.room_id is not None:
        return identity.room_id
    if (
        identity.channel == "headless"
        and identity.requester_id
        and identity.thread_id is None
        and identity.resolved_thread_id is None
        and identity.session_id is not None
    ):
        if is_headless_session_id(identity.session_id):
            return identity.session_id
        child = re.fullmatch(r"delegate:([^:]+):([^:]+):([0-9a-f]{32})", identity.session_id)
        if (
            child is not None
            and child[2] == identity.agent_name
            and all(AGENT_NAME_PATTERN.fullmatch(name) for name in child.group(1, 2))
        ):
            return f"headless:delegate:{child[3]}"
    msg = "Durable execution requires a conversation or a verified headless session."
    raise ValueError(msg)


type SerializedToolExecutionIdentity = dict[str, object]


_TOOL_EXECUTION_IDENTITY_OPTIONAL_PAYLOAD_FIELDS = (
    "requester_id",
    "room_id",
    "thread_id",
    "resolved_thread_id",
    "session_id",
    "tenant_id",
    "account_id",
    "transport_agent_name",
)


def serialize_tool_execution_identity(identity: ToolExecutionIdentity) -> SerializedToolExecutionIdentity:
    """Return a JSON-safe payload for one execution identity."""
    return cast("SerializedToolExecutionIdentity", asdict(identity))


def parse_tool_execution_identity_payload(
    payload: object,
    *,
    error_prefix: str = "Tool execution_identity",
) -> ToolExecutionIdentity:
    """Parse one JSON execution-identity payload, raising ``TypeError`` under ``error_prefix`` when it is unreadable."""
    if not isinstance(payload, dict):
        msg = f"{error_prefix} must be an object"
        raise TypeError(msg)

    raw_payload = cast("dict[str, object]", payload)
    channel = raw_payload.get("channel")
    if channel not in get_args(ExecutionChannel):
        msg = f"{error_prefix}.channel must be matrix, openai_compat, headless, or mcp"
        raise TypeError(msg)

    agent_name = raw_payload.get("agent_name")
    if not isinstance(agent_name, str) or not agent_name.strip():
        msg = f"{error_prefix}.agent_name must be a non-empty string"
        raise TypeError(msg)

    optional_values: dict[str, str | None] = {}
    for field_name in _TOOL_EXECUTION_IDENTITY_OPTIONAL_PAYLOAD_FIELDS:
        value = raw_payload.get(field_name)
        if value is not None and not isinstance(value, str):
            msg = f"{error_prefix}.{field_name} must be a string when present"
            raise TypeError(msg)
        optional_values[field_name] = value

    return ToolExecutionIdentity(channel=cast("ExecutionChannel", channel), agent_name=agent_name, **optional_values)


@dataclass(frozen=True)
class ResolvedWorkerTarget:
    """Resolved worker target carried through tool construction and sandbox routing.

    This layer still uses `worker_scope` because it is about worker reuse/routing.
    Private agents reach this seam through the already-derived execution scope from
    `private.per`; do not read this field as the raw authored agent config.
    """

    worker_scope: WorkerScope | None
    routing_agent_name: str | None
    execution_identity: ToolExecutionIdentity | None
    tenant_id: str | None
    account_id: str | None
    worker_key: str | None
    private_agent_names: frozenset[str] | None = None
    # The resolving turn's dedicated compute, kept even when a plugin uses this target later.
    # Not compared: equality asks whether the agent, requester, and state scope match, not which worker runs calls.
    placement: WorkerPlacement | None = field(default=None, compare=False)

    @property
    def thread_worker_key(self) -> str | None:
        """Return the exact automatic thread route, if any; explicit placements are not thread workers."""
        if isinstance(self.placement, ThreadWorkerPlacement) and (key := normal_worker_key(self)) is not None:
            return placement_worker_key(key, self.placement)
        return None


_STORED_TARGET_VERSION = 2
# LEGACY_COMPAT: version 1 stored worker targets, which have no placement key.
# Legacy format: a dump_worker_target object with "version": 1 and no "placement" key.
# Last legacy release: every release from v2026.11.264 (which added stored targets) through the last one before
# this change writes version 1, v2026.11.265 included; the release with this change writes version 2, which adds
# "placement".
# Handling: load_worker_target reads it with no placement, so it reaches the agent's normal worker as before.
# Coverage: tests/test_worker_target_storage.py::test_a_version_1_target_loads_without_a_placement
_LEGACY_STORED_TARGET_VERSION = 1
# The stored format of each version, spelled out so that a new field of these dataclasses fails the round trip tests
# instead of changing what plugins have stored.
_LEGACY_STORED_TARGET_KEYS = frozenset(
    {
        "version",
        "worker_scope",
        "routing_agent_name",
        "execution_identity",
        "tenant_id",
        "account_id",
        "worker_key",
        "private_agent_names",
    },
)
_STORED_TARGET_KEYS = _LEGACY_STORED_TARGET_KEYS | {"placement"}
_STORED_IDENTITY_KEYS = frozenset(
    {
        "channel",
        "agent_name",
        "requester_id",
        "room_id",
        "thread_id",
        "resolved_thread_id",
        "session_id",
        "tenant_id",
        "account_id",
        "transport_agent_name",
    },
)
_STORED_TARGET_STRINGS = ("routing_agent_name", "tenant_id", "account_id", "worker_key")


def dump_worker_target(target: ResolvedWorkerTarget) -> dict[str, object]:
    """Return a JSON-safe copy of ``target`` that ``load_worker_target`` reads back, for a plugin to store."""
    identity = target.execution_identity
    names = target.private_agent_names
    placement = target.placement
    stored_placement = (
        {"thread": True}
        if isinstance(placement, ThreadWorkerPlacement)
        else (asdict(placement) if placement is not None else None)
    )
    if isinstance(placement, DedicatedWorkerPlacement) and placement.sandbox is not None:
        assert stored_placement is not None
        stored_placement["sandbox"] = placement.sandbox.to_stored_dict()
    return {
        "version": _STORED_TARGET_VERSION,
        "worker_scope": target.worker_scope,
        "routing_agent_name": target.routing_agent_name,
        "execution_identity": serialize_tool_execution_identity(identity) if identity is not None else None,
        "tenant_id": target.tenant_id,
        "account_id": target.account_id,
        "worker_key": target.worker_key,
        "private_agent_names": sorted(names) if names is not None else None,
        "placement": stored_placement,
    }


def load_worker_target(data: object) -> ResolvedWorkerTarget:
    """Return the target ``dump_worker_target`` stored, else raise ``ValueError``.

    It refuses a target whose worker key or private-agent visibility is not what its own scope, agent, and identity
    resolve, so stored data never pairs one person's or agent's identity with another's worker.
    """
    if not isinstance(data, dict) or "version" not in data:
        msg = "A stored worker target is an object with a version key."
        raise ValueError(msg)
    stored = cast("dict[str, object]", data)
    version = stored["version"]
    # ``type`` rather than ``==``, which takes ``true`` and ``1.0`` for ``1``.
    if type(version) is not int or version not in (_LEGACY_STORED_TARGET_VERSION, _STORED_TARGET_VERSION):
        msg = f"Unknown stored worker target version: {version!r}."
        raise ValueError(msg)
    keys = _STORED_TARGET_KEYS if version == _STORED_TARGET_VERSION else _LEGACY_STORED_TARGET_KEYS
    if set(stored) != keys:
        msg = f"A stored worker target of version {version} has exactly the keys {sorted(keys)}."
        raise ValueError(msg)
    scope, identity, names = stored["worker_scope"], stored["execution_identity"], stored["private_agent_names"]
    placement = stored.get("placement")
    strings = {name: stored[name] for name in _STORED_TARGET_STRINGS}
    if (
        scope not in (None, *get_args(WorkerScope))
        or any(value is not None and not isinstance(value, str) for value in strings.values())
        or (names is not None and not (isinstance(names, list) and all(isinstance(name, str) for name in names)))
        or (identity is not None and not (isinstance(identity, dict) and set(identity) == _STORED_IDENTITY_KEYS))
        or (placement is not None and not _is_stored_placement(placement))
    ):
        msg = "A stored worker target holds a value dump_worker_target never writes."
        raise ValueError(msg)
    try:
        identity = parse_tool_execution_identity_payload(identity) if identity is not None else None
    except TypeError as error:
        msg = f"A stored worker target holds a value dump_worker_target never writes: {error}."
        raise ValueError(msg) from None
    target = ResolvedWorkerTarget(
        worker_scope=cast("WorkerScope | None", scope),
        execution_identity=identity,
        private_agent_names=frozenset(cast("list[str]", names)) if names is not None else None,
        placement=_load_stored_placement(cast("dict[str, object]", placement), identity)
        if placement is not None
        else None,
        **cast("dict[str, str | None]", strings),
    )
    agent = target.routing_agent_name
    visibilities = (
        {_turn_private_agent_names(target.worker_scope, agent, is_private=private) for private in (False, True)}
        if agent is not None
        else {None}
    )
    # The target is what a turn of its agent resolves, whether that agent is private or not.
    if target not in (
        resolve_worker_target(
            target.worker_scope,
            agent,
            execution_identity=identity,
            tenant_id=target.tenant_id,
            account_id=target.account_id,
            private_agent_names=visibility,
        )
        for visibility in visibilities
    ):
        msg = "A stored worker target names another worker than its own scope, agent, and identity resolve."
        raise ValueError(msg)
    return target


# LEGACY_COMPAT: version 2 stored worker target placements without the "sandbox" key.
# Legacy format: a placement dict with only {"subagent_id", "resource_profile"}.
# Last legacy release: v2026.11.690; the release with this change writes {"subagent_id", "resource_profile", "sandbox"}.
# Handling: load_worker_target accepts both 2-key and 3-key placement dicts, defaulting missing "sandbox" to None.
# Coverage: tests/test_worker_target_storage.py::test_a_legacy_two_key_placement_loads_without_sandbox
_LEGACY_STORED_PLACEMENT_KEYS = frozenset({"subagent_id", "resource_profile"})
_STORED_PLACEMENT_KEYS = _LEGACY_STORED_PLACEMENT_KEYS | {"sandbox"}


def _is_stored_sandbox(sandbox: object) -> bool:
    try:
        spec = WorkerSandboxConfig.from_stored_dict(sandbox)
    except ValueError:
        return False
    return spec is None or spec.network is None


def _is_stored_placement(placement: object) -> bool:
    """Return whether ``placement`` is a placement ``dump_worker_target`` writes."""
    if isinstance(placement, dict) and set(placement) == {"thread"}:
        return placement["thread"] is True
    if not isinstance(placement, dict) or set(placement) not in (_LEGACY_STORED_PLACEMENT_KEYS, _STORED_PLACEMENT_KEYS):
        return False
    fields = cast("dict[str, object]", placement)
    subagent_id, profile = fields["subagent_id"], fields["resource_profile"]
    return (
        isinstance(subagent_id, str)
        and _PIN_ID_PATTERN.fullmatch(subagent_id) is not None
        and profile in (None, *SCRIPT_RESOURCE_PROFILE_NAMES)
        and _is_stored_sandbox(fields.get("sandbox"))
    )


def _load_stored_placement(
    fields: dict[str, object],
    identity: ToolExecutionIdentity | None,
) -> WorkerPlacement:
    if "thread" in fields:
        thread = ThreadWorkerPlacement.from_identity(identity)
        if thread is None:
            msg = "A stored worker target's thread placement requires a resolved Matrix thread."
            raise ValueError(msg)
        return thread
    return DedicatedWorkerPlacement(
        subagent_id=cast("str", fields["subagent_id"]),
        resource_profile=cast("Any", fields["resource_profile"]),
        sandbox=WorkerSandboxConfig.from_stored_dict(fields.get("sandbox")),
    )


# The identity a runner without a Matrix conversation binds for the calls it runs; a conversation's context names
# its own. Only ``runtime_context.detached_tool_scope``, ``runtime_context.member_tool_scope``, and the worker's
# sandbox runner bind it; everything else reads ``runtime_context.current_execution_identity()``.
_DETACHED_EXECUTION_IDENTITY: ContextVar[ToolExecutionIdentity | None] = ContextVar(
    "detached_execution_identity",
    default=None,
)


def detached_execution_identity() -> ToolExecutionIdentity | None:
    """Return the identity the running call's runner bound outside any Matrix conversation."""
    return _DETACHED_EXECUTION_IDENTITY.get()


@contextmanager
def bind_detached_execution_identity(identity: ToolExecutionIdentity | None) -> Iterator[None]:
    """Bind ``identity`` as the running call's identity where no Matrix conversation names one."""
    token = _DETACHED_EXECUTION_IDENTITY.set(identity)
    try:
        yield
    finally:
        _DETACHED_EXECUTION_IDENTITY.reset(token)


def normalize_worker_key_part(value: str) -> str:
    """Return one normalized worker-key component."""
    normalized = re.sub(r"[^a-zA-Z0-9._@+-]+", "_", value.strip()).strip("_")
    return normalized or "default"


def worker_id_for_key(worker_key: str, *, prefix: str) -> str:
    """Return a DNS-safe resource name for one worker key (63-char label limit)."""
    digest = hashlib.sha256(worker_key.encode("utf-8")).hexdigest()[:_WORKER_ID_DIGEST_LENGTH]
    normalized_prefix = re.sub(r"[^a-z0-9-]+", "-", prefix.lower()).strip("-") or _DEFAULT_WORKER_NAME_PREFIX
    max_prefix_length = _DNS_LABEL_MAX_LENGTH - len(digest) - 1
    return f"{normalized_prefix[:max_prefix_length].rstrip('-')}-{digest}"


def _encode_worker_requester_part(value: str) -> str:
    return "~" + quote(value, safe="._:@+-")


def runtime_tenant_id(runtime_paths: RuntimePaths) -> str | None:
    """Return the deployment's tenant ID at the runtime ingress boundary."""
    return runtime_paths.env_value("CUSTOMER_ID")


def build_tool_execution_identity(
    *,
    channel: ExecutionChannel,
    agent_name: str,
    transport_agent_name: str | None = None,
    runtime_paths: RuntimePaths,
    requester_id: str | None,
    room_id: str | None,
    thread_id: str | None,
    resolved_thread_id: str | None,
    session_id: str | None,
) -> ToolExecutionIdentity:
    """Build the ingress execution identity for one request or shared materialization."""
    return ToolExecutionIdentity(
        channel=channel,
        agent_name=agent_name,
        transport_agent_name=transport_agent_name or agent_name,
        requester_id=requester_id,
        room_id=room_id,
        thread_id=thread_id,
        resolved_thread_id=resolved_thread_id,
        session_id=session_id,
        tenant_id=runtime_tenant_id(runtime_paths),
        account_id=runtime_paths.env_value("ACCOUNT_ID"),
    )


def build_requester_execution_identity(
    *,
    agent_name: str,
    runtime_paths: RuntimePaths,
    requester_id: str | None,
) -> ToolExecutionIdentity:
    """Build the Matrix execution identity that resolves one requester's state outside any conversation.

    Without a requester it resolves only shared and unscoped state.
    """
    return build_tool_execution_identity(
        channel="matrix",
        agent_name=agent_name,
        runtime_paths=runtime_paths,
        requester_id=requester_id,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )


def resolve_worker_target(
    worker_scope: WorkerScope | None,
    routing_agent_name: str | None,
    execution_identity: ToolExecutionIdentity | None,
    *,
    tenant_id: str | None = None,
    account_id: str | None = None,
    private_agent_names: frozenset[str] | None = None,
) -> ResolvedWorkerTarget:
    """Resolve one explicit worker target for tool construction and sandbox routing."""
    effective_agent_name = routing_agent_name
    if effective_agent_name is None and execution_identity is not None:
        effective_agent_name = execution_identity.agent_name

    resolved_execution_identity = _resolve_execution_identity_for_worker_scope(
        worker_scope,
        agent_name=effective_agent_name,
        execution_identity=execution_identity,
        tenant_id=tenant_id,
        account_id=account_id,
    )
    worker_key = (
        resolve_worker_key(worker_scope, resolved_execution_identity, agent_name=effective_agent_name)
        if worker_scope is not None and resolved_execution_identity is not None
        else None
    )
    return ResolvedWorkerTarget(
        worker_scope=worker_scope,
        routing_agent_name=effective_agent_name,
        execution_identity=resolved_execution_identity,
        tenant_id=(
            tenant_id or (resolved_execution_identity.tenant_id if resolved_execution_identity is not None else None)
        ),
        account_id=(
            account_id or (resolved_execution_identity.account_id if resolved_execution_identity is not None else None)
        ),
        worker_key=worker_key,
        private_agent_names=private_agent_names,
    )


def build_worker_target_from_runtime_env(
    worker_scope: WorkerScope | None,
    routing_agent_name: str | None,
    execution_identity: ToolExecutionIdentity | None,
    runtime_paths: RuntimePaths,
    *,
    private_agent_names: frozenset[str] | None = None,
) -> ResolvedWorkerTarget:
    """Build one worker target at the ingress boundary from runtime tenant/account env."""
    return resolve_worker_target(
        worker_scope,
        routing_agent_name,
        execution_identity=execution_identity,
        tenant_id=runtime_tenant_id(runtime_paths),
        account_id=runtime_paths.env_value("ACCOUNT_ID"),
        private_agent_names=private_agent_names,
    )


def build_agent_toolkit_worker_target(
    worker_scope: WorkerScope | None,
    agent_name: str,
    *,
    is_private: bool,
    execution_identity: ToolExecutionIdentity | None,
    runtime_paths: RuntimePaths,
) -> ResolvedWorkerTarget:
    """Build the worker target used when constructing one agent's registered toolkits.

    Single source of truth for the `private_agent_names` derivation shared by
    agent toolkit construction and dispatch-time tool composition.
    """
    return build_worker_target_from_runtime_env(
        worker_scope,
        agent_name,
        execution_identity=execution_identity,
        runtime_paths=runtime_paths,
        private_agent_names=_turn_private_agent_names(worker_scope, agent_name, is_private=is_private),
    )


def _turn_private_agent_names(
    worker_scope: WorkerScope | None,
    agent_name: str,
    *,
    is_private: bool,
) -> frozenset[str] | None:
    """Return the private agents a turn of ``agent_name`` sees in its worker: itself when private, on user_agent only."""
    if worker_scope != "user_agent":
        return None
    return frozenset({agent_name}) if is_private else frozenset()


def worker_scope_allows_shared_only_integrations(worker_scope: WorkerScope | None) -> bool:
    """Return whether a worker scope can use shared-only dashboard integrations."""
    return worker_scope in (None, "shared")


def supports_tool_name_for_worker_scope(name: str, worker_scope: WorkerScope | None) -> bool:
    """Return whether one tool/integration name is supported for the effective execution scope."""
    return name not in _SHARED_ONLY_INTEGRATION_NAMES or worker_scope_allows_shared_only_integrations(worker_scope)


def unsupported_shared_only_integration_names(
    names: list[str],
    worker_scope: WorkerScope | None,
) -> list[str]:
    """Return shared-only integration names that are invalid for the effective execution scope."""
    if worker_scope_allows_shared_only_integrations(worker_scope):
        return []
    return [name for name in names if name in _SHARED_ONLY_INTEGRATION_NAMES]


def unsupported_shared_only_integration_message(
    name: str,
    worker_scope: WorkerScope | None,
    *,
    agent_name: str | None = None,
    subject: str = "Integration",
    scope_label: str | None = None,
) -> str:
    """Return the user-facing error for shared-only integrations on isolating scopes."""
    resolved_scope_label = scope_label or (
        f"execution_scope={worker_scope}" if worker_scope is not None else "unscoped"
    )
    agent_detail = f"Agent '{agent_name}' uses " if agent_name else "This request uses "
    return (
        f"{subject} '{name}' is only supported for shared deployment credentials or agents with "
        f"worker_scope=shared. {agent_detail}{resolved_scope_label}."
    )


def resolve_worker_key(
    worker_scope: WorkerScope,
    identity: ToolExecutionIdentity,
    *,
    agent_name: str | None = None,
) -> str | None:
    """Derive a stable worker key from scope and execution identity."""
    tenant_key = normalize_worker_key_part(identity.tenant_id or identity.account_id or "default")
    effective_agent_name = normalize_worker_key_part(agent_name or identity.agent_name)
    if worker_scope == "shared":
        return f"v1:{tenant_key}:shared:{effective_agent_name}"
    if worker_scope not in ("user", "user_agent"):
        msg = f"Unknown worker scope: {worker_scope}"
        raise ValueError(msg)
    if not identity.requester_id:
        return None
    requester_key = _encode_worker_requester_part(identity.requester_id)
    if worker_scope == "user":
        return f"v1:{tenant_key}:user:{requester_key}"
    return f"v1:{tenant_key}:user_agent:{requester_key}:{effective_agent_name}"


def resolve_unscoped_worker_key(
    agent_name: str,
    *,
    tenant_id: str | None = None,
    account_id: str | None = None,
) -> str:
    """Derive a stable backend worker key for unscoped sandbox execution.

    Pass the tenant and account of the resolved worker target, which already fall back to its execution identity's.
    """
    tenant_key = normalize_worker_key_part(tenant_id or account_id or "default")
    effective_agent_name = normalize_worker_key_part(agent_name)
    return f"v1:{tenant_key}:unscoped:{effective_agent_name}"


def _pinned_worker_key(kind: _PinnedWorkerKind, state_scope_worker_key: str, pin_id: str) -> str:
    """Pin a worker of its own below the normal worker key whose workspaces and credentials it serves.

    The pin is one ``<kind>=<id>`` part before the normal key's last part, the shape
    ``resolve_state_scope_worker_key`` validates. No generated tenant, agent, or requester part contains ``=``, so
    ``pinned_worker_state_scope_key`` can find the pin even though requester parts contain ``:``.
    """
    if not _PIN_ID_PATTERN.fullmatch(pin_id):
        msg = f"A {kind} worker key requires a 32-character lowercase hex ID."
        raise ValueError(msg)
    if resolved_worker_key_scope(state_scope_worker_key) is None or "=" in state_scope_worker_key:
        msg = f"A {kind} worker key requires a resolved, unpinned worker key."
        raise ValueError(msg)
    parts = state_scope_worker_key.split(":")
    return ":".join((*parts[:-1], f"{kind}={pin_id}", parts[-1]))


def subagent_worker_key(state_scope_worker_key: str, subagent_id: str) -> str:
    """Return the key of one subagent's own worker, which serves its normal worker's workspaces and credentials."""
    return _pinned_worker_key("subagent", state_scope_worker_key, subagent_id)


def named_worker_key(state_scope_worker_key: str, pin_id: str) -> str:
    """Return the key of one worker a reply's calls name, which serves its normal worker's workspaces and credentials.

    ``pin_id`` is the owning reply's digest of the name, so the name itself never reaches a key.
    """
    return _pinned_worker_key("named", state_scope_worker_key, pin_id)


def thread_worker_key(state_scope_worker_key: str, room_id: str, thread_id: str) -> str:
    """Return the key of one conversation thread's worker, which serves its normal worker's workspaces and credentials.

    The pin is a digest of the room and thread, so neither ID reaches a key.
    """
    pin_id = hashlib.sha256(f"{room_id}\0{thread_id}".encode()).hexdigest()[:32]
    return _pinned_worker_key("thread", state_scope_worker_key, pin_id)


def placement_worker_key(
    normal_key: str,
    placement: WorkerPlacement,
) -> str:
    """Resolve the exact compute key for a placement without changing its state key."""
    if isinstance(placement, ThreadWorkerPlacement):
        return thread_worker_key(normal_key, placement.room_id, placement.thread_id)
    return subagent_worker_key(normal_key, placement.subagent_id)


def pinned_worker_kind(worker_key: str) -> _PinnedWorkerKind | None:
    """Return what a pinned key's worker is pinned to, or None for a key without a pin."""
    parts = worker_key.split(":")
    pin = _PIN_PATTERN.fullmatch(parts[-2]) if len(parts) >= 5 else None
    if pin is None or resolved_worker_key_scope(":".join((*parts[:-2], parts[-1]))) is None:
        return None
    return cast("_PinnedWorkerKind", pin["kind"])


def pinned_worker_state_scope_key(worker_key: str) -> str | None:
    """Return the normal worker key a pinned key serves, or None for a key without a pin."""
    if pinned_worker_kind(worker_key) is None:
        return None
    parts = worker_key.split(":")
    return ":".join((*parts[:-2], parts[-1]))


def normal_worker_key(worker_target: ResolvedWorkerTarget) -> str | None:
    """Return the key of the worker a target's calls reach on a dedicated backend, or None when none resolves.

    A scoped target names its key; an unscoped one gets its agent's unscoped key.
    """
    if worker_target.worker_scope is not None:
        return worker_target.worker_key
    if worker_target.routing_agent_name is None:
        return None
    return resolve_unscoped_worker_key(
        agent_name=worker_target.routing_agent_name,
        tenant_id=worker_target.tenant_id,
        account_id=worker_target.account_id,
    )


def resolved_worker_key_scope(worker_key: str) -> ResolvedWorkerKeyScope | None:
    """Return the parsed scope discriminator for one resolved worker key."""
    parts = worker_key.split(":")
    if len(parts) < 4 or parts[0] != "v1":
        return None
    scope = parts[2]
    if scope not in {"shared", "user", "user_agent", "unscoped"}:
        return None
    return scope


def requires_explicit_private_agent_visibility(worker_key: str) -> bool:
    """Return whether visible private-agent names must be supplied for this worker."""
    return resolved_worker_key_scope(worker_key) == "user_agent"


def worker_key_agent_name(worker_key: str) -> str | None:
    """Return the encoded agent name for one resolved worker key, when present."""
    scope = resolved_worker_key_scope(worker_key)
    if scope is None or scope == "user":
        return None
    parts = worker_key.split(":")
    # The agent is a key's last part; a user_agent key also names its requester before it, and a pinned key its pin.
    if scope == "user_agent":
        return parts[-1] if len(parts) >= 5 else None
    return parts[-1]


def _resolve_execution_identity_for_worker_scope(
    worker_scope: WorkerScope | None,
    execution_identity: ToolExecutionIdentity | None = None,
    *,
    agent_name: str | None = None,
    tenant_id: str | None = None,
    account_id: str | None = None,
) -> ToolExecutionIdentity | None:
    """Resolve the execution identity used for worker scope decisions.

    Shared-scope state can be resolved from agent identity plus tenant/account
    even when no live request context exists yet. Isolating scopes still
    require an explicit execution identity.
    """
    if execution_identity is not None:
        return execution_identity

    if worker_scope != "shared" or agent_name is None:
        return None

    if tenant_id is None and account_id is None:
        return None

    return ToolExecutionIdentity(
        channel="matrix",
        agent_name=agent_name,
        requester_id=None,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
        tenant_id=tenant_id,
        account_id=account_id,
    )


def worker_log_id(worker_key: str) -> str:
    """Return the digest that names a worker in logs, because worker keys embed requester identifiers.

    `worker_dir_name` ends with it, so a logged worker can be found on disk.
    """
    return hashlib.sha256(worker_key.encode("utf-8")).hexdigest()[:16]


def worker_dir_name(worker_key: str) -> str:
    """Return a stable filesystem-safe dirname for a worker key."""
    prefix = normalize_worker_dir_part(worker_key)
    prefix = prefix[:_WORKER_DIRNAME_MAX_PREFIX_LENGTH].rstrip("._-")
    if not prefix:
        prefix = "worker"
    return f"{prefix}-{worker_log_id(worker_key)}"


def worker_root_path(base_storage_path: Path, worker_key: str) -> Path:
    """Return the persistent runtime root path for a worker key."""
    return _scoped_root(base_storage_path, DEFAULT_WORKER_STORAGE_SUBPATH_PREFIX, worker_dir_name(worker_key))


def shared_storage_root(base_storage_path: Path) -> Path:
    """Return the canonical shared storage root.

    Callers must pass the actual shared storage root, not an `agents/<name>` or
    `workers/<name>` child path. Security-sensitive path checks should fail closed
    rather than guess by peeling path segments based only on directory names.
    """
    return base_storage_path.expanduser().resolve()


def _scoped_root(base_storage_path: Path, parent_dirname: str, dir_name: str) -> Path:
    resolved_base_path = shared_storage_root(base_storage_path)
    if resolved_base_path.parent.name == parent_dirname and resolved_base_path.name == dir_name:
        return resolved_base_path
    return resolved_base_path / parent_dirname / dir_name


def agent_scope_root_path(base_storage_path: Path, agent_name: str) -> Path:
    """Return the shared agent scope path (the workspace parent, not primary state)."""
    return _scoped_root(base_storage_path, "agents", normalize_worker_dir_part(agent_name))


def private_instances_root_path(base_storage_path: Path) -> Path:
    """Return the directory that holds every worker-scoped private-instance namespace."""
    return shared_storage_root(base_storage_path) / _PRIVATE_INSTANCE_ROOT_DIRNAME


def private_instance_scope_root_path(base_storage_path: Path, worker_key: str) -> Path:
    """Return the canonical shared root for one worker-scoped private-instance namespace."""
    return _scoped_root(base_storage_path, _PRIVATE_INSTANCE_ROOT_DIRNAME, worker_dir_name(worker_key))


def written_by_other_workers(
    relative_path: Path,
    worker_roots: Path = Path(DEFAULT_WORKER_STORAGE_SUBPATH_PREFIX),
) -> bool:
    """Return whether sandbox workers can write below this storage-relative path."""
    parts = relative_path.parts
    return (
        relative_path.is_relative_to(worker_roots)
        or parts[:1] in {(_PRIVATE_INSTANCE_ROOT_DIRNAME,), (SHARED_DIRECTORIES_DIRNAME,)}
        or (parts[:1] == ("agents",) and parts[2:3] == (_AGENT_WORKSPACE_DIRNAME,))
    )


def private_root_name(agent_name: str, authored_root: str | None) -> str:
    """Return the private workspace path below the private instance's agent directory."""
    return authored_root or f"{agent_name}_data"


def visible_workspace_roots(
    base_storage_path: Path,
    worker_key: str,
    policies: Mapping[str, ResolvedAgentPolicy],
    *,
    private_agent_names: frozenset[str],
    user_scope_agent_name: str | None = None,
) -> tuple[Path, ...]:
    """Return the canonical workspaces one worker key may mount and work in.

    Workers see only workspaces, never the state roots or private scopes around them.
    A ``user`` key is a per-requester workstation that sees every ``worker_scope: user``
    agent's workspace, private ones below its own scope, unless narrowed to one
    authorized ``user_scope_agent_name``. A ``user_agent`` key of an
    agent in ``private_agent_names`` sees only that private workspace, so a stale
    policy never widens it to the shared one.
    """
    # A pinned worker sees what its normal worker sees, from that worker's private scope.
    worker_key = pinned_worker_state_scope_key(worker_key) or worker_key
    scope = resolved_worker_key_scope(worker_key)
    if scope == "user":
        return tuple(
            private_instance_scope_root_path(base_storage_path, worker_key)
            / agent_name
            / private_root_name(agent_name, policy.private_root)
            if policy.is_private
            else agent_workspace_root_path(base_storage_path, agent_name)
            for agent_name, policy in sorted(policies.items())
            if policy.effective_execution_scope == "user"
            and (user_scope_agent_name is None or agent_name == user_scope_agent_name)
        )
    agent_name = worker_key_agent_name(worker_key) if scope is not None else None
    if agent_name is None:
        return ()
    if scope == "user_agent" and agent_name in private_agent_names:
        policy = policies.get(agent_name)
        root = private_root_name(agent_name, policy.private_root if policy is not None else None)
        return (private_instance_scope_root_path(base_storage_path, worker_key) / agent_name / root,)
    return (agent_workspace_root_path(base_storage_path, agent_name),)


def agent_workspace_root_path(base_storage_path: Path, agent_name: str) -> Path:
    """Return the canonical workspace root for one agent."""
    return agent_scope_root_path(base_storage_path, agent_name) / _AGENT_WORKSPACE_DIRNAME


def agent_workspace_relative_path(path_text: str) -> Path:
    """Validate and normalize a path that must live inside an agent workspace."""
    normalized_text = path_text.strip()
    if not normalized_text:
        msg = "Agent-owned paths must not be empty."
        raise ValueError(msg)
    if "$" in normalized_text:
        msg = f"Agent-owned paths must be workspace-relative literals, not env-variable references: {path_text}"
        raise ValueError(msg)

    candidate = Path(normalized_text).expanduser()
    if candidate.is_absolute():
        msg = f"Agent-owned paths must be workspace-relative, not absolute: {path_text}"
        raise ValueError(msg)

    if ".." in candidate.parts:
        msg = f"Agent-owned paths must stay within the agent workspace: {path_text}"
        raise ValueError(msg)

    return candidate


def _resolve_agent_workspace_target(relative_path: Path, *, agent_root: Path) -> Path:
    candidate = (agent_root / relative_path).resolve()
    resolved_root = agent_root.resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        msg = f"Agent-owned paths must stay within {resolved_root}: {relative_path}"
        raise ValueError(msg) from exc
    return candidate


def resolve_agent_owned_path(
    path_text: str,
    *,
    agent_name: str,
    base_storage_path: Path,
) -> Path:
    """Resolve one agent-owned path into the canonical shared agent workspace.

    Durable agent files are shared per agent across all requesters and worker scopes.
    ``worker_scope`` only changes which runtime executes the tool call, not which
    files are authoritative.
    """
    relative_target = agent_workspace_relative_path(path_text)
    lexical_workspace_root = agent_workspace_root_path(base_storage_path, agent_name)
    agent_workspace_root = lexical_workspace_root.resolve()
    if agent_workspace_root != lexical_workspace_root:
        # Workers of older releases could replace the workspace; the mount planner refuses such links too.
        msg = f"Agent workspace must not be reached through a link: {lexical_workspace_root}"
        raise ValueError(msg)
    return _resolve_agent_workspace_target(relative_target, agent_root=agent_workspace_root)
