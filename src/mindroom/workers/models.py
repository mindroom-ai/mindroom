"""Backend-neutral worker models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path
    from uuid import UUID

    from mindroom.agent_policy import ResolvedAgentPolicy
    from mindroom.config.main import Config
    from mindroom.workers.backend import WorkerBackend

__all__ = [
    "LABEL_TAILNET_SSH",
    "LABEL_TAILNET_SSH_RELEASE",
    "LABEL_WORKER_SANDBOX",
    "SANDBOX_ALLOWED_TOOLKITS",
    "SANDBOX_RUNNER_API_ROOT",
    "SCRIPT_RESOURCE_PROFILE_NAMES",
    "WORKER_SSH_PORT",
    "ConfiguredWorkerBackend",
    "ProgressSink",
    "ScriptResourceProfile",
    "ScriptResourceProfileName",
    "ScriptResourceProfiles",
    "WorkerEnvironment",
    "WorkerHandle",
    "WorkerLaunchConfig",
    "WorkerMaintenanceResult",
    "WorkerOperation",
    "WorkerReadyPhase",
    "WorkerReadyProgress",
    "WorkerSandboxConfig",
    "WorkerSpec",
    "WorkerSshEndpoint",
    "WorkerStatus",
    "normalize_sandbox_runner_api_root",
    "process_worker_key",
    "runner_operation_url",
    "worker_api_endpoint",
    "worker_api_root",
]

WorkerStatus = Literal["starting", "ready", "idle", "failed"]
WorkerReadyPhase = Literal["cold_start", "waiting", "preparing", "ready", "failed"]
WorkerOperation = Literal[
    "execute",
    "leases",
    "save-attachment",
    "view-file",
    "script-run",
    "scripts",
    "execute-cancel",
    "shell-scope-kill",
]
ScriptResourceProfileName = Literal["small", "standard", "large"]
SCRIPT_RESOURCE_PROFILE_NAMES: frozenset[ScriptResourceProfileName] = frozenset(get_args(ScriptResourceProfileName))
# The port a worker's sshd listens on, and the label on a container whose launch passed the tailnet SSH rule.
WORKER_SSH_PORT = 2222
LABEL_TAILNET_SSH = "mindroom.ai/tailnet-ssh"
LABEL_TAILNET_SSH_RELEASE = "mindroom.ai/tailnet-ssh-release"
LABEL_WORKER_SANDBOX = "mindroom.ai/worker-sandbox"


@dataclass(frozen=True, slots=True)
class ScriptResourceProfile:
    """The exact CPU and memory requests and limits of one script resource profile."""

    requests: dict[str, str]
    limits: dict[str, str]


@dataclass(frozen=True, slots=True)
class ScriptResourceProfiles:
    """The script resource profiles a backend enforces, and the one a launch gets when it names none."""

    default_profile: ScriptResourceProfileName
    profiles: dict[ScriptResourceProfileName, ScriptResourceProfile]


@dataclass(frozen=True, slots=True)
class WorkerLaunchConfig:
    """What a dedicated worker launches with, derived once from the applied config.

    Only ``digest`` takes part in comparison, so two launches compare cheaply.
    The mappings are shared: a consumer that rewrites them copies them first.
    """

    config: Config = field(compare=False, repr=False)
    config_data: Mapping[str, object] = field(compare=False, repr=False)
    agent_policies: Mapping[str, ResolvedAgentPolicy] = field(compare=False, repr=False)
    tool_validation_snapshot: Mapping[str, Mapping[str, object]] = field(compare=False, repr=False)
    grantable_credentials: frozenset[str] = field(compare=False)
    digest: str
    # The configured paths of the enabled plugins whose manifests set ``worker_preload``.
    worker_preload_plugins: tuple[str, ...] = field(default=(), compare=False)


SANDBOX_ALLOWED_TOOLKITS = frozenset({"shell", "filesystem"})


@dataclass(frozen=True, slots=True)
class WorkerSandboxConfig:
    """Sandbox isolation for a worker: optional workspace-relative directory mount and read-only flag."""

    mount_dir: str | None = None
    mount_read_only: bool = False
    network: bool | None = None  # None keeps the Kubernetes sandbox format.

    def to_stored_dict(self) -> dict[str, str | bool | None]:
        """Encode the local-only field only for local sandboxes."""
        stored: dict[str, str | bool | None] = {"mount_dir": self.mount_dir, "mount_read_only": self.mount_read_only}
        if self.network is not None:
            stored["network"] = self.network
        return stored

    def workspace_description(self) -> str:
        """Return one prompt line describing the workspace mounted in this sandbox."""
        if self.mount_dir is None:
            return "Workspace: isolated scratch directory only (no agent workspace files are mounted)."
        mode = "read-only" if self.mount_read_only else "read-write"
        return f"Workspace: mounted subdirectory `{self.mount_dir}` ({mode})."

    @classmethod
    def from_stored_dict(
        cls,
        data: object,
        *,
        allow_instance: bool = False,
    ) -> WorkerSandboxConfig | None:
        """Validate and decode a stored sandbox dict (or None); raise ValueError on corruption."""
        if data is None:
            return None
        if allow_instance and isinstance(data, cls):
            return data
        if not isinstance(data, dict) or set(data) - {"network"} != {"mount_dir", "mount_read_only"}:
            msg = "Invalid stored worker sandbox specification."
            raise ValueError(msg)
        mount_dir, mount_read_only = data["mount_dir"], data["mount_read_only"]
        network = data.get("network")
        if type(mount_read_only) is not bool or ("network" in data and type(network) is not bool):
            msg = "Invalid stored worker sandbox specification."
            raise ValueError(msg)
        if mount_dir is None:
            if mount_read_only or network is not None:
                msg = "Invalid stored worker sandbox specification."
                raise ValueError(msg)
        elif not isinstance(mount_dir, str) or not mount_dir or "\x00" in mount_dir:
            msg = "Invalid stored worker sandbox specification."
            raise ValueError(msg)
        return cls(mount_dir=mount_dir, mount_read_only=mount_read_only, network=network)


@dataclass(frozen=True, slots=True)
class WorkerEnvironment:
    """An operator-selected runner image, locked at named-worker admission."""

    alias: str
    image: str
    description: str = field(compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class WorkerSpec:
    """Stable worker request resolved from worker-routing semantics.

    A dedicated backend provisions it from the applied launch it reads inside the worker's lock.
    ``mirror_grantable_credentials`` mirrors the launch's grantable credentials into the worker; scripts mirror none.
    ``wait_for_setup`` is False for a caller that needs the worker to answer and not its tool runtime: one that only
    shows the worker, or a streamed command. It says nothing about the worker, so it is left out of comparisons.
    """

    worker_key: str
    private_agent_names: frozenset[str] | None = None
    mirror_grantable_credentials: bool = True
    state_scope_worker_key: str | None = None
    resource_profile: ScriptResourceProfileName | None = None
    sandbox: WorkerSandboxConfig | None = None
    wait_for_setup: bool = field(default=True, compare=False)
    # The authorized self-copy agent when mount_dir needs to narrow a shared user scope.
    sandbox_agent_name: str | None = None
    environment: WorkerEnvironment | None = None


@dataclass(frozen=True, slots=True)
class WorkerSshEndpoint:
    """Where a worker launched with the tailnet SSH mark serves sshd.

    ``projection_dir`` is the primary's path to the worker's ``.runtime/ssh``, which sshd reads its files from.
    """

    host: str
    port: int
    projection_dir: Path


@dataclass(frozen=True, slots=True)
class WorkerHandle:
    """Generic worker handle used by the execution layer."""

    worker_id: str
    worker_key: str
    endpoint: str
    auth_token: str | None
    status: WorkerStatus
    backend_name: str
    last_used_at: float
    created_at: float
    last_started_at: float | None = None
    startup_count: int = 0
    failure_count: int = 0
    failure_reason: str | None = None
    debug_metadata: dict[str, str] = field(default_factory=dict)
    ssh_endpoint: WorkerSshEndpoint | None = None
    # What the backend runs the worker as, when it can tell one from its replacement under the same key, which may
    # count its starts from one again; a failure names it, so a late one never stops the replacement.
    incarnation: str | None = None
    # The dedicated runner's pin when it receives an opaque key instead of the primary's worker scope.
    runner_worker_key: str | None = None


@dataclass(frozen=True, slots=True)
class WorkerMaintenanceResult:
    """Workers changed by one backend maintenance pass."""

    cleaned: tuple[WorkerHandle, ...]
    reconciled: tuple[WorkerHandle, ...]


@dataclass(frozen=True, slots=True)
class WorkerReadyProgress:
    """Progress event emitted while a worker is warming up."""

    phase: WorkerReadyPhase
    worker_key: str
    backend_name: str
    elapsed_seconds: float
    error: str | None = None


ProgressSink = Callable[[WorkerReadyProgress], None]


@dataclass(frozen=True, slots=True)
class ConfiguredWorkerBackend:
    """One reading of the selected worker backend's settings.

    ``signature`` changes whenever these settings would build a different manager.
    ``cleanup_signature`` names the workers that manager owns, which outlive routine changes of its settings.
    ``build`` constructs the manager from this same reading; its dedicated workers launch from ``current_launch``.
    """

    signature: tuple[str, ...]
    cleanup_signature: tuple[str, ...]
    build: Callable[[Callable[[], WorkerLaunchConfig]], WorkerBackend]


SANDBOX_RUNNER_API_ROOT = "/api/sandbox-runner"
_API_ROUTES = {
    "script-run": "scripts/run",
    "execute-cancel": "execute/cancel",
    "shell-scope-kill": "execute/shell-scope/kill",
}


def normalize_sandbox_runner_api_root(url: str) -> str:
    """Normalize a sandbox-runner base URL, API root, or execute endpoint into its API root; blank stays blank."""
    normalized = url.strip().rstrip("/")
    if not normalized or normalized.endswith(SANDBOX_RUNNER_API_ROOT):
        return normalized
    if normalized.endswith("/execute"):
        return normalized.removesuffix("/execute")
    return f"{normalized}{SANDBOX_RUNNER_API_ROOT}"


def runner_operation_url(api_root: str, operation: WorkerOperation) -> str:
    """Return the URL of one operation under a sandbox runner's API root."""
    return f"{api_root}/{_API_ROUTES.get(operation, operation)}"


def worker_api_endpoint(handle: WorkerHandle, operation: WorkerOperation) -> str:
    """Return the API endpoint for one worker operation."""
    if operation == "execute":
        return handle.endpoint
    return runner_operation_url(worker_api_root(handle), operation)


def worker_api_root(handle: WorkerHandle) -> str:
    """Return the root of one worker's sandbox runner API, under which it serves each operation."""
    return handle.debug_metadata.get("api_root", handle.endpoint.removesuffix("/execute").rstrip("/"))


def process_worker_key(base_worker_key: str, *, process_id: UUID) -> str:
    """Pin a background script process to a user-agent key without changing its final agent."""
    parts = base_worker_key.split(":")
    if len(parts) < 5 or parts[0] != "v1" or parts[2] != "user_agent" or not parts[-1]:
        msg = "Isolated processes require a resolved user-agent worker key."
        raise ValueError(msg)
    return ":".join((*parts[:-1], f"script-{process_id.hex}", parts[-1]))
