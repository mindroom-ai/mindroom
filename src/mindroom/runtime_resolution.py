"""Authoritative runtime resolution for one agent materialization."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from yaml import YAMLError

from mindroom.config.resolution import agent_knowledge_base_ids, agent_policy
from mindroom.constants import (
    RuntimePaths,
    config_relative_path,
    resolve_config_relative_path,
    resolve_config_relative_path_preserving_leaf,
    resolve_session_state_root,
)
from mindroom.private_storage.private_instance_identity_store import (
    PrivateInstanceIdentity,
    PrivateInstanceIdentityError,
    complete_private_workspace,
    ensure_private_instance_anchor,
    ensure_private_instance_identity,
    is_recorded_private_instance,
)
from mindroom.private_storage.workspace_reservations import workspace_is_reserved
from mindroom.requester_identity import is_access_checked_requester_id
from mindroom.tool_system.worker_routing import (
    agent_scope_root_path,
    build_agent_toolkit_worker_target,
    build_requester_execution_identity,
    private_instance_scope_root_path,
    private_root_name,
    resolve_worker_key,
    shared_storage_root,
    written_by_other_workers,
)
from mindroom.workers.backend_kinds import worker_backend_kind
from mindroom.workers.placements import ThreadWorkerPlacement, placement_for_session
from mindroom.workspaces import (
    ResolvedAgentWorkspace,
    confined_directory_path,
    ensure_workspace_knowledge_links,
    resolve_agent_workspace_from_scope,
    resolve_workspace_relative_path,
    runs_in_sandbox_runner,
)

if TYPE_CHECKING:
    from mindroom.agent_policy import ResolvedAgentPolicy
    from mindroom.config.main import Config
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity, WorkerScope


@dataclass(frozen=True)
class ResolvedAgentExecution:
    """Resolved execution scope for one `(agent_name, execution_identity)` materialization.

    ``worker_target`` is the agent's own worker target, which its toolkits and every operation on its behalf use.
    """

    agent_name: str
    policy: ResolvedAgentPolicy
    worker_target: ResolvedWorkerTarget

    def tool_worker_target(self, config: Config, paths: RuntimePaths) -> ResolvedWorkerTarget:
        """Place actual turn tools without changing the agent's normal state or room-level controls."""
        identity = self.execution_identity
        placement = placement_for_session(identity.session_id) if identity is not None else None
        if placement is None and config.agents[self.agent_name].thread_workers:
            thread = ThreadWorkerPlacement.from_identity(identity)
            if thread is not None and worker_backend_kind(paths).dedicated:
                return replace(self.worker_target, placement=thread)
        return replace(self.worker_target, placement=placement) if placement is not None else self.worker_target

    @property
    def execution_scope(self) -> WorkerScope | None:
        """Return the agent's effective execution scope."""
        return self.policy.effective_execution_scope

    @property
    def execution_identity(self) -> ToolExecutionIdentity | None:
        """Return the execution identity the worker target resolved."""
        return self.worker_target.execution_identity

    @property
    def worker_key(self) -> str | None:
        """Return the worker key of the agent's worker target."""
        return self.worker_target.worker_key

    @property
    def is_private(self) -> bool:
        """Return whether the resolved execution uses a private agent definition."""
        return self.policy.is_private


@dataclass(frozen=True)
class ResolvedAgentRuntime:
    """Resolved runtime state for one `(agent_name, execution_identity)` materialization."""

    execution: ResolvedAgentExecution
    scope_path: Path
    state_root: Path
    session_state_root: Path
    workspace: ResolvedAgentWorkspace


@dataclass(frozen=True)
class ResolvedAgentStorage:
    """Purely resolved state roots for one agent execution without workspace reconciliation."""

    execution: ResolvedAgentExecution
    scope_path: Path
    state_root: Path
    session_state_root: Path

    def workspace_is_reserved(self, runtime_paths: RuntimePaths) -> bool:
        """Return whether primary tracking marks this workspace as mount-only."""
        return (
            self.execution.policy.private_workspace_enabled
            and self.execution.execution_scope == "user"
            and not runs_in_sandbox_runner(runtime_paths)
            and workspace_is_reserved(
                shared_storage_root(runtime_paths.storage_root),
                self.scope_path,
                self.private_leaf,
            )
        )

    @property
    def private_leaf(self) -> str:
        """The configured leaf path relative to a private agent root."""
        return Path(private_root_name(self.execution.agent_name, self.execution.policy.private_root)).as_posix()

    def with_workspace(self, workspace: ResolvedAgentWorkspace) -> ResolvedAgentRuntime:
        """Combine these storage roots with a resolved workspace."""
        return ResolvedAgentRuntime(
            self.execution,
            self.scope_path,
            self.state_root,
            self.session_state_root,
            workspace,
        )

    def workspace(
        self,
        config: Config,
        runtime_paths: RuntimePaths,
        *,
        create: bool = False,
    ) -> ResolvedAgentWorkspace:
        """Resolve this storage scope's workspace without reconciling knowledge links."""
        return resolve_agent_workspace_from_scope(
            self.execution.agent_name,
            config,
            runtime_paths=runtime_paths,
            scope_root=shared_storage_root(runtime_paths.storage_root) / self.scope_path,
            use_private_scope=self.execution.policy.private_workspace_enabled,
            create=create,
        )


@dataclass(frozen=True)
class ResolvedKnowledgeBinding:
    """Resolved storage and watcher behavior for one knowledge base in one execution scope."""

    base_id: str
    storage_root: Path
    knowledge_path: Path
    incremental_sync_on_access: bool


def resolve_agent_execution(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> ResolvedAgentExecution:
    """Resolve one agent's execution scope for the current runtime context."""
    policy = agent_policy(config, agent_name)
    execution_scope = policy.effective_execution_scope
    if policy.is_private:
        if execution_identity is None:
            msg = f"Private agent '{agent_name}' requires an active execution identity to resolve requester-local state"
            raise ValueError(msg)
        if not execution_identity.requester_id or not execution_identity.requester_id.strip():
            msg = f"Private agent '{agent_name}' requires a requester identity to resolve requester-local state"
            raise ValueError(msg)
        # MindRoom's own accounts act for no one, so they never own a private instance.
        if not is_access_checked_requester_id(execution_identity.requester_id, config, runtime_paths):
            msg = f"Private agent '{agent_name}' requires a human or bot-account requester to resolve requester-local state"
            raise ValueError(msg)
    worker_target = build_agent_toolkit_worker_target(
        execution_scope,
        agent_name,
        is_private=policy.is_private,
        execution_identity=execution_identity,
        runtime_paths=runtime_paths,
    )
    if policy.is_private and worker_target.worker_key is None:
        msg = f"Private agent '{agent_name}' could not resolve a worker key for execution scope '{execution_scope}'"
        raise ValueError(msg)
    return ResolvedAgentExecution(agent_name=agent_name, policy=policy, worker_target=worker_target)


def record_private_instance_owner(
    agent_name: str,
    resolved_execution: ResolvedAgentExecution,
    runtime_paths: RuntimePaths,
    *,
    state_only: bool = False,
) -> PrivateInstanceIdentity | None:
    """Record a private owner, with a discoverable state anchor for real state-only use."""
    # An identity record in primary-only tracking is never written by a runner.
    if not resolved_execution.policy.private_workspace_enabled or runs_in_sandbox_runner(runtime_paths):
        return None
    execution_identity = resolved_execution.execution_identity
    worker_key = resolved_execution.worker_key
    if execution_identity is None or worker_key is None or execution_identity.requester_id is None:
        msg = f"Private agent '{agent_name}' has unresolved private execution state"
        raise ValueError(msg)
    identity = ensure_private_instance_identity(
        runtime_paths.storage_root,
        worker_key=worker_key,
        requester_id=execution_identity.requester_id,
    )
    if identity is not None and state_only:
        ensure_private_instance_anchor(runtime_paths.storage_root, identity, agent_name)
    return identity


def resolve_agent_runtime(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    *,
    create: bool = False,
    for_tools: bool = False,
) -> ResolvedAgentRuntime:
    """Resolve one agent's canonical runtime roots for the current execution scope."""
    resolved_storage = resolve_agent_storage(
        agent_name,
        config,
        runtime_paths,
        execution_identity=execution_identity,
    )
    resolved_execution = resolved_storage.execution
    owner = record_private_instance_owner(agent_name, resolved_execution, runtime_paths) if create else None
    workspace_owner = owner if resolved_execution.execution_scope == "user" else None
    if workspace_owner is not None:
        ensure_private_instance_anchor(
            runtime_paths.storage_root,
            workspace_owner,
            agent_name,
            workspace=resolved_storage.private_leaf,
        )

    workspace = resolved_storage.workspace(config, runtime_paths, create=create)
    if create or (workspace.root.exists() and not resolved_storage.workspace_is_reserved(runtime_paths)):
        workspace_knowledge_root = resolve_workspace_relative_path(
            workspace.root,
            "knowledge",
            field_name="workspace knowledge root",
        )
        protected_knowledge_paths = {
            configured_path
            for base_config in config.knowledge_bases.values()
            if (
                configured_path := resolve_config_relative_path_preserving_leaf(base_config.path, runtime_paths)
            ).is_relative_to(workspace_knowledge_root)
        }
        knowledge_paths: dict[str, Path] = {}
        for base_id in agent_knowledge_base_ids(config, agent_name):
            base_config = config.get_knowledge_base_config(base_id)
            if config.get_private_knowledge_base_agent(base_id) is None:
                knowledge_paths[base_id] = resolve_config_relative_path(base_config.path, runtime_paths).resolve()
            else:
                knowledge_paths[base_id] = resolve_workspace_relative_path(
                    workspace.root,
                    base_config.path,
                    field_name="private.knowledge.path",
                )
        ensure_workspace_knowledge_links(
            workspace.root,
            knowledge_paths=knowledge_paths,
            protected_paths=protected_knowledge_paths,
        )
    if workspace_owner is not None:
        complete_private_workspace(
            runtime_paths.storage_root,
            resolved_storage.scope_path,
            resolved_storage.private_leaf,
        )
    runtime = resolved_storage.with_workspace(workspace)
    if not for_tools:
        return runtime
    target = resolved_execution.tool_worker_target(config, runtime_paths)
    return replace(runtime, execution=replace(resolved_execution, worker_target=target))


def resolve_shared_agent_state_root(agent_name: str, runtime_paths: RuntimePaths) -> Path:
    """Inspect a shared progress owner; external targets have no storage-relative cursor key."""
    root = shared_storage_root(runtime_paths.storage_root)
    scope = agent_scope_root_path(root, agent_name).relative_to(root)
    candidate = (root / "agent_state" / scope).resolve()
    return _primary_agent_state_path(root, scope) if candidate.is_relative_to(root) else candidate


def _primary_agent_state_path(root: Path, scope: Path) -> Path:
    return confined_directory_path(root, Path("agent_state") / scope, field_name="Agent state root")


def resolve_agent_storage(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> ResolvedAgentStorage:
    """Resolve the logical scope and primary roots without touching a workspace."""
    resolved_execution = resolve_agent_execution(
        agent_name,
        config,
        runtime_paths,
        execution_identity=execution_identity,
    )
    if resolved_execution.policy.private_workspace_enabled:
        worker_key = resolved_execution.worker_key
        if worker_key is None:
            msg = f"Private agent '{agent_name}' could not resolve a worker key"
            raise ValueError(msg)
        scope_root = private_instance_scope_root_path(runtime_paths.storage_root, worker_key) / agent_name
    else:
        scope_root = agent_scope_root_path(runtime_paths.storage_root, agent_name)
    storage_root = shared_storage_root(runtime_paths.storage_root)
    scope_path = scope_root.relative_to(storage_root)
    state_root = _primary_agent_state_path(storage_root, scope_path)
    return ResolvedAgentStorage(
        execution=resolved_execution,
        scope_path=scope_path,
        state_root=state_root,
        session_state_root=resolve_session_state_root(state_root, runtime_paths),
    )


def resolve_recorded_private_storage(
    agent_name: str,
    requester_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[ResolvedAgentStorage | None, tuple[str, Path | None] | None]:
    """Resolve an exact owner; on failure pair the agent with its scope, or None if the scope could not be resolved."""
    private = config.agents[agent_name].private
    assert private is not None
    root = runtime_paths.storage_root
    scope_dir = None
    try:
        identity = build_requester_execution_identity(
            agent_name=agent_name,
            runtime_paths=runtime_paths,
            requester_id=requester_id,
        )
        if (worker_key := resolve_worker_key(private.per, identity)) is None:
            return None, None
        scope_dir = private_instance_scope_root_path(root, worker_key)
        if is_recorded_private_instance(root, worker_key, requester_id, strict=True):
            resolved = resolve_agent_storage(agent_name, config, runtime_paths, identity)
            if resolved.execution.worker_key == worker_key and resolved.scope_path == (
                scope_dir / agent_name
            ).relative_to(root):
                return resolved, None
    except (OSError, ValueError, RuntimeError, YAMLError) as exc:
        if scope_dir is None or not isinstance(exc, PrivateInstanceIdentityError) or isinstance(exc.__cause__, OSError):
            return None, (agent_name, scope_dir)
    return None, None


def shared_knowledge_path(raw_path: str, runtime_paths: RuntimePaths) -> Path:
    """Resolve one shared knowledge path, following no link below storage that workers write; others follow links."""
    lexical = Path(os.path.normpath(config_relative_path(raw_path, runtime_paths)))
    storage_root = shared_storage_root(runtime_paths.storage_root)
    lexical_storage_root = Path(os.path.normpath(runtime_paths.storage_root.expanduser().absolute()))
    for spelling in dict.fromkeys((lexical_storage_root, storage_root)):
        if lexical.is_relative_to(spelling):
            relative = lexical.relative_to(spelling)
            if relative.parts[:1] == ("agents",) or written_by_other_workers(relative):
                return resolve_workspace_relative_path(storage_root, relative, field_name="shared knowledge base path")
    return resolve_config_relative_path(raw_path, runtime_paths).resolve()


def _private_knowledge_index_root(runtime_paths: RuntimePaths, scope_path: Path) -> Path:
    """Keep the pre-v2 absolute logical path as the hash input for private indexes."""
    storage_root = shared_storage_root(runtime_paths.storage_root)
    namespace = hashlib.sha256(str(storage_root / scope_path).encode("utf-8")).hexdigest()[:32]
    return storage_root / "knowledge_db" / "private" / namespace


def resolve_knowledge_binding(
    base_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    *,
    start_watchers: bool = True,
    create: bool = False,
) -> ResolvedKnowledgeBinding:
    """Resolve one knowledge base to its effective storage and workspace-derived path."""
    base_config = config.get_knowledge_base_config(base_id)
    refresh_enabled = base_config.watch or base_config.git is not None
    effective_agent_name = config.get_private_knowledge_base_agent(base_id)
    if effective_agent_name is None:
        knowledge_path = shared_knowledge_path(base_config.path, runtime_paths)
        return ResolvedKnowledgeBinding(
            base_id=base_id,
            storage_root=runtime_paths.storage_root.expanduser().resolve(),
            knowledge_path=knowledge_path,
            # Polled shared bases (Git, or local with poll_interval_seconds) refresh through STALE scheduling
            # after their interval; Git bases never use READY access scheduling.
            incremental_sync_on_access=base_config.watch and base_config.git is None and not start_watchers,
        )

    agent_runtime = resolve_agent_runtime(
        effective_agent_name,
        config,
        runtime_paths,
        execution_identity=execution_identity,
        create=create,
    )
    return ResolvedKnowledgeBinding(
        base_id=base_id,
        storage_root=_private_knowledge_index_root(runtime_paths, agent_runtime.scope_path),
        knowledge_path=resolve_workspace_relative_path(
            agent_runtime.workspace.root,
            base_config.path,
            field_name=f"knowledge base '{base_id}' path",
        ),
        incremental_sync_on_access=(
            refresh_enabled and (agent_runtime.execution.policy.private_agent_knowledge_enabled or not start_watchers)
        ),
    )


__all__ = [
    "ResolvedAgentExecution",
    "ResolvedAgentRuntime",
    "ResolvedAgentStorage",
    "ResolvedKnowledgeBinding",
    "record_private_instance_owner",
    "resolve_agent_execution",
    "resolve_agent_runtime",
    "resolve_agent_storage",
    "resolve_knowledge_binding",
    "resolve_recorded_private_storage",
    "resolve_shared_agent_state_root",
    "shared_knowledge_path",
]
