"""Resolve the child a subagent call starts or continues, before authorizing the turn."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from mindroom.agent_cli.session import headless_agent_cli_endpoint
from mindroom.delegation.fork_policy import SessionForkError
from mindroom.delegation.forking import verify_subagent_fork_history
from mindroom.delegation.lifecycle import live_delegation_config, running_child_run
from mindroom.delegation.personas import (
    caller_knowledge_names,
    caller_skill_names,
    caller_toolkit_names,
    follow_up_refusal,
    resolve_persona_request,
    workflow_participant_refusal,
)
from mindroom.delegation.recovery import load_settled_subagent
from mindroom.delegation.sessions import (
    SUBAGENT_BUSY,
    SubagentSessionError,
    resolve_subagent_id,
)
from mindroom.delegation.state import TERMINAL_CHILD_STATUSES, display_title
from mindroom.delegation.workers import (
    dedicated_worker_refusal,
    local_sandbox_eligible,
    local_sandbox_request,
    parse_delegation_sandbox,
    sandbox_persona_refusal,
    validate_sandbox_child,
)
from mindroom.tool_system.context_scope import get_detached_requester_context
from mindroom.tool_system.runtime_context import live_plugins
from mindroom.workers.models import WorkerSandboxConfig
from mindroom.workers.sandbox_mounts import validate_sandbox_option_types

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from mindroom.agent_modes import AgentMode
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.forking import SubagentForkCut
    from mindroom.delegation.state import DelegationChild, SubagentPersona
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workers.models import ScriptResourceProfileName

__all__ = [
    "DelegationTarget",
    "lookup_follow_up_target",
    "minimal_mode_refusal",
    "resolve_fresh_target",
    "resolve_run_subagent_target",
]


@dataclass(frozen=True)
class DelegationTarget:
    """Validated destination and task for a fresh or continued subagent."""

    agent_name: str
    task: str
    previous_child: DelegationChild | None = None
    # What people watching the run see it as (``display_title``); empty when the call named none.
    title: str = ""
    agent_mode: AgentMode = "standard"
    persona: SubagentPersona | None = None
    model: str | None = None
    dedicated_worker: bool = False
    resource_profile: ScriptResourceProfileName | None = None
    sandbox: WorkerSandboxConfig | None = None
    fork: SubagentForkCut | None = None

    @property
    def saved_model(self) -> str | None:
        """A follow-up without a new choice reauthorizes the child's saved model."""
        return (
            self.previous_child.requested_model_name if self.previous_child is not None and self.model is None else None
        )


@dataclass(frozen=True)
class _FollowUpLookup:
    """Outcome of looking up a follow-up subagent: resolved target, missing session, or policy/sandbox refusal."""

    target: DelegationTarget | None = None
    refusal: str | None = None
    unavailable: bool = False


def minimal_mode_refusal(
    agent_mode: AgentMode,
    *,
    execution_identity: ToolExecutionIdentity | None,
    runtime_context: ToolRuntimeContext | None,
) -> str | None:
    """Refuse minimal subagents without a Matrix runtime or a headless CLI endpoint."""
    if agent_mode != "minimal":
        return None
    if runtime_context is not None and (execution_identity is None or execution_identity.channel == "matrix"):
        return None
    if (
        runtime_context is None
        and headless_agent_cli_endpoint(execution_identity) is not None
        and get_detached_requester_context() is not None
    ):
        return None
    return (
        "Cannot delegate: minimal mode requires an active Matrix conversation context or a headless CLI endpoint; "
        "omit minimal=true."
    )


async def _load_settled_target(
    subagent_id: str,
    owner: ToolExecutionIdentity,
    config: Config,
    paths: RuntimePaths,
    depth: int,
) -> DelegationChild:
    resolved_id = await resolve_subagent_id(subagent_id, owner=owner, runtime_paths=paths, depth=depth)
    return await load_settled_subagent(resolved_id, owner=owner, config=config, runtime_paths=paths, depth=depth)


async def lookup_follow_up_target(
    args: Mapping[str, object],
    *,
    owner: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    depth: int,
    workflow_run_id: str | None = None,
) -> _FollowUpLookup:
    """Resolve a follow-up child while distinguishing unavailable session files from permission/sandbox refusals."""
    subagent_id, task = args.get("subagent_id"), args.get("message")
    if not isinstance(subagent_id, str) or not isinstance(task, str):
        return _FollowUpLookup(refusal="Cannot continue: subagent_id and message must be strings.")
    live_config = live_delegation_config(config)
    try:
        previous_child = await _load_settled_target(subagent_id, owner, live_config, runtime_paths, depth)
    except SubagentSessionError as error:
        return _FollowUpLookup(refusal=str(error), unavailable=error.unavailable)
    if _local_child(previous_child) and (workflow_run_id is not None or _inside_workflow()):
        return _FollowUpLookup(refusal="Cannot continue a local directory sandbox in a workflow.")
    if refusal := previous_child.fork_follow_up_refusal(workflow_run_id):
        return _FollowUpLookup(refusal=refusal)
    refusal = follow_up_refusal(
        previous_child.persona,
        owner.agent_name,
        live_config,
        live_plugins(live_config, runtime_paths).tools,
        delegation_depth=depth,
    ) or validate_sandbox_child(
        previous_child,
        live_config,
        runtime_paths,
        caller_name=owner.agent_name,
        # Full validation runs on the authorized turn, not while resolving its handle.
        check_mount=False,
    )
    if refusal is not None:
        return _FollowUpLookup(refusal=refusal)
    return _FollowUpLookup(
        target=DelegationTarget(
            previous_child.child_agent_name,
            task,
            previous_child=previous_child,
            model=cast("str | None", args.get("model")),
            dedicated_worker=previous_child.dedicated_worker,
            resource_profile=previous_child.worker_resource_profile,
            sandbox=previous_child.worker_sandbox,
        ),
    )


def _local_child(child: DelegationChild) -> bool:
    return child.worker_sandbox is not None and child.worker_sandbox.network is not None


def _inside_workflow() -> bool:
    return (run := running_child_run()) is not None and run.child.workflow_run_id is not None


async def resolve_run_subagent_target(  # noqa: C901, PLR0911, PLR0912
    args: Mapping[str, object],
    *,
    caller_name: str,
    owner: ToolExecutionIdentity | None,
    config: Config,
    runtime_paths: RuntimePaths,
    depth: int,
    workspace_root: Callable[[], Path],
    cap: SubagentPersona | None,
) -> DelegationTarget | str:
    """Resolve a new child's options and, for a fork, its exact history prefix."""
    fork_of, at_turn = args.get("fork_of"), args.get("at_turn")
    source = None
    config = live_delegation_config(config)
    if fork_of is None and at_turn is not None:
        return "Cannot delegate: at_turn requires fork_of."
    if fork_of is not None:
        if owner is None:
            return "Cannot fork subagent: requester authorization is unavailable."
        if not isinstance(fork_of, str) or not fork_of.strip():
            return "Cannot delegate: fork_of must be a subagent ID string."
        if at_turn is not None and (isinstance(at_turn, bool) or not isinstance(at_turn, int) or at_turn < 1):
            return "Cannot delegate: at_turn must be a positive integer."
        try:
            source = await _load_settled_target(fork_of.strip(), owner, config, runtime_paths, depth)
        except SubagentSessionError as exc:
            return str(exc)
        if _local_child(source):
            return "Cannot fork a local directory sandbox."
        if refusal := source.fork_follow_up_refusal(None) or workflow_participant_refusal(source.persona):
            return refusal
        if source.status not in TERMINAL_CHILD_STATUSES:
            return SUBAGENT_BUSY
        agent, requested = source.child_agent_name, args.get("agent_name")
        if (caller_name if requested is None else requested) != agent:
            return f"Cannot fork subagent: it runs as '{agent}'; pass agent_name=\"{agent}\"."
    target = resolve_fresh_target(
        args,
        source=source,
        owner=owner,
        caller_name=caller_name,
        config=config,
        runtime_paths=runtime_paths,
        depth=depth,
        workspace_root=workspace_root,
        cap=cap,
    )
    if isinstance(target, str) or source is None:
        return target
    if (
        source.worker_sandbox is not None
        and target.sandbox is None
        and not any(args.get(key) is False for key in ("sandbox", "dedicated_worker"))
    ):
        return (
            "Cannot fork subagent: it runs in a sandbox. Pass dedicated_worker=true with its sandbox options "
            "to keep one, or dedicated_worker=false or sandbox=false to leave it."
        )
    try:
        cut = await verify_subagent_fork_history(source, config, runtime_paths, cast("int | None", at_turn))
    except SessionForkError as exc:
        return str(exc)
    return replace(target, fork=cut)


def resolve_fresh_target(
    args: Mapping[str, object],
    *,
    source: DelegationChild | None = None,
    owner: ToolExecutionIdentity | None = None,
    caller_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    depth: int,
    workspace_root: Callable[[], Path],
    cap: SubagentPersona | None,
) -> DelegationTarget | str:
    """Resolve a fresh child and any persona it authors.

    ``cap`` is the calling subagent's authored persona, if any. Mounts are resolved only after authorization.
    """
    child_name, task, minimal = args.get("agent_name"), args.get("task"), args.get("minimal")
    model, title = cast("str | None", args.get("model")), args.get("title")
    if child_name is None:
        child_name = caller_name
    if (refusal := _option_refusal(minimal, title)) or not isinstance(child_name, str) or not isinstance(task, str):
        return refusal or "Cannot delegate: task must be a string and agent_name must be a string or null."
    local = local_sandbox_request(args, runtime_paths)
    parsed = (
        _local_sandbox_options(args, owner) if local else parse_delegation_sandbox(args, runtime_paths=runtime_paths)
    )
    if isinstance(parsed, str):
        return parsed
    dedicated_worker, resource_profile, sandbox = parsed
    if local and (
        child_name != caller_name or not local_sandbox_eligible(caller_name, config, runtime_paths, owner, cap)
    ):
        return "Local directory sandbox requires unrestricted self-copy shell access in the Linux primary."
    if dedicated_worker and (
        refusal := dedicated_worker_refusal(
            caller_name,
            live_delegation_config(config),
            runtime_paths,
            resource_profile=resource_profile,
            sandbox=sandbox,
            child_name=child_name,
        )
    ):
        return refusal
    request = resolve_persona_request(
        caller_name=caller_name,
        agent_name=child_name,
        system_prompt=args.get("system_prompt"),
        tools=args.get("tools"),
        skills=args.get("skills"),
        knowledge=args.get("knowledge"),
        profile=args.get("profile"),
        model=model,
        minimal=True if local else cast("bool | None", minimal),
        workspace_root=workspace_root,
        # The copy runs one level deeper, where delegate may no longer be offered.
        available_toolkits=lambda: caller_toolkit_names(
            caller_name,
            (live_config := live_delegation_config(config)),
            live_plugins(live_config, runtime_paths).tools,
            delegation_depth=depth + 1,
        ),
        available_skills=lambda: caller_skill_names(
            caller_name,
            live_delegation_config(config),
            runtime_paths,
            workspace_root(),
        ),
        available_knowledge=lambda: caller_knowledge_names(caller_name, live_delegation_config(config)),
        cap=cap,
        source=source,
    )
    refusal = (
        request
        if isinstance(request, str)
        else (sandbox_persona_refusal(request.persona, request.agent_mode) if sandbox is not None else None)
    )
    if refusal is not None:
        return refusal
    assert not isinstance(request, str)
    model = source.requested_model_name if request.model is None and source is not None else request.model
    if (
        model is None
        and child_name == caller_name
        and (caller := live_delegation_config(config).agents.get(caller_name))
    ):
        model = caller.default_subagent_model
    return DelegationTarget(
        child_name,
        task,
        # Stored, copied to follow-ups, and shown as the same short value.
        title=display_title(title),
        agent_mode="standard" if local else request.agent_mode,
        persona=request.persona,
        model=model,
        dedicated_worker=dedicated_worker,
        resource_profile=resource_profile,
        sandbox=sandbox,
    )


def _local_sandbox_options(  # noqa: PLR0911 - incompatible option refusals
    args: Mapping[str, object],
    owner: ToolExecutionIdentity | None,
) -> tuple[bool, None, WorkerSandboxConfig] | str:
    if owner is None or _inside_workflow():
        return "Cannot run a local directory sandbox in a workflow or without a requester identity."
    if args.get("fork_of") is not None:
        return "Cannot fork into a local directory sandbox."
    if args.get("resource_profile") is not None or any(
        args.get(key) is not None and args[key] is not False for key in ("sandbox", "dedicated_worker")
    ):
        return "Cannot combine a local directory sandbox with dedicated worker options."
    network = args.get("network")
    if network is not None and type(network) is not bool:
        return "Local sandbox network must be a boolean."
    try:
        _, mount, read_only = validate_sandbox_option_types(None, args.get("mount_dir"), args.get("mount_read_only"))
    except ValueError as exc:
        return str(exc)
    if not mount or not mount.strip():
        return "Local sandbox network and mount_read_only require mount_dir."
    return False, None, WorkerSandboxConfig(mount, bool(read_only), network is not False)


def _option_refusal(minimal: object, title: object) -> str | None:
    """Say why a call's ``minimal`` or ``title`` is unusable; a call stored before the title, or a direct one, has none."""
    if minimal is not None and not isinstance(minimal, bool):
        return "Cannot delegate: minimal must be a boolean or null."
    if title is not None and (not isinstance(title, str) or not title.strip()):
        return "Cannot delegate: title must name the task in a few words."
    return None
