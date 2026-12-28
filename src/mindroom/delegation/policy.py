"""Authorize delegated tasks and parent steering before they cross a model route."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from mindroom.config.models import split_model_reference
from mindroom.delegation.audit import record_child_steering, record_undelivered_child_steering
from mindroom.delegation.state import child_execution_identity
from mindroom.hooks.context import DelegationDispatch
from mindroom.hooks.types import EVENT_DELEGATION_BEFORE_DISPATCH
from mindroom.logging_config import get_logger
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.tool_hooks import check_delegation_dispatch

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.lifecycle import ChildRunObservation
    from mindroom.delegation.state import DelegationChild
    from mindroom.delegation.steering import SteeringNote
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "DelegationGrant",
    "DelegationTurnOperation",
    "SteeringDispatchSnapshot",
    "authorize_child_route",
    "check_child_dispatch_policy",
    "check_dispatch_policy",
    "delegation_grant",
    "delegation_route_destination",
    "live_delegation_config",
    "recheck_steering_models",
]

logger = get_logger(__name__)

type DelegationGrant = Literal["delegate", "workflow"]
type DelegationTurnOperation = Literal["start", "continue"]
type _DelegationOperation = DelegationTurnOperation | Literal["steer"]
type _Route = tuple[str | None, str | None]


def delegation_grant(child: DelegationChild) -> DelegationGrant:
    """Name the caller permission that authorizes this child: its delegate allowlist, or the workflow tool it runs under."""
    return "workflow" if child.workflow_run_id is not None else "delegate"


def live_delegation_config(config: Config) -> Config:
    """Return the live config for delegation admission, or the snapshot if there is no live source."""
    context = get_tool_runtime_context()
    if context is not None:
        return context.current_config
    detached = get_detached_requester_context()
    live = detached.config_provider() if detached is not None else None
    return live if live is not None else config


def delegation_route_destination(config: Config, model_name: str) -> tuple[object, ...] | None:
    """Return the destination of the alias, independent of its reasoning level."""
    model = config.models.get(split_model_reference(model_name)[0])
    return None if model is None else model.configured_destination()


def _destination_drifted(
    pinned_config: Config,
    live_config: Config,
    resolved_model: str,
    destination: tuple[object, ...] | None,
) -> bool:
    """Across snapshots, require a known, unchanged destination."""
    if live_config is pinned_config:
        return False
    return destination is None or destination != delegation_route_destination(live_config, resolved_model)


def _has_dispatch_hooks(config: Config, runtime_paths: RuntimePaths) -> bool:
    return config_plugins(config, runtime_paths).hooks.has_hooks(EVENT_DELEGATION_BEFORE_DISPATCH)


@dataclass(frozen=True, slots=True)
class SteeringDispatchSnapshot:
    """The child's pinned adapter config and whether it started under a dispatch policy."""

    config: Config
    has_policy: bool

    @classmethod
    def capture(cls, config: Config, runtime_paths: RuntimePaths) -> SteeringDispatchSnapshot:
        """Retain hook presence even if a reload later removes the plugin from the published generation."""
        return cls(config, _has_dispatch_hooks(config, runtime_paths))

    def drifted(self, live: Config, resolved_model: str, runtime_paths: RuntimePaths) -> bool:
        """Refuse a repointed adapter only when the pinned or live config has a dispatch policy."""
        return _destination_drifted(
            self.config,
            live,
            resolved_model,
            delegation_route_destination(self.config, resolved_model),
        ) and (
            self.has_policy
            or _has_dispatch_hooks(self.config, runtime_paths)
            or _has_dispatch_hooks(live, runtime_paths)
        )


async def check_child_dispatch_policy(
    child: DelegationChild,
    *,
    task: str,
    operation: _DelegationOperation,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    route: _Route | None = None,
) -> str | None:
    """Ask the live deny-only policy about a child dispatch, on its current or a prospective route."""
    requested, resolved = route if route is not None else (child.requested_model_name, child.model_name)
    return await _check_child_content(
        child,
        task=task,
        operation=operation,
        caller_name=child.caller_agent_name,
        depth=child.depth - 1,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=execution_identity,
        requested_model=requested,
        resolved_model=resolved,
    )


async def _check_child_content(
    child: DelegationChild,
    *,
    task: str,
    operation: _DelegationOperation,
    caller_name: str,
    depth: int,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    requested_model: str | None,
    resolved_model: str | None,
) -> str | None:
    return await check_dispatch_policy(
        caller_name=caller_name,
        agent_name=child.child_agent_name,
        task=task,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=execution_identity,
        depth=depth,
        operation=operation,
        grant=delegation_grant(child),
        requested_model=requested_model,
        resolved_model=resolved_model,
        subagent_id=child.subagent_id,
        session_id=child.session_id,
        has_persona_override=child.persona is not None,
        has_tool_override=child.persona is not None and child.persona.tools is not None,
        dedicated_worker=child.dedicated_worker,
        has_fork=child.forked_from_subagent_id is not None or child.workflow_fork_policy is not None,
    )


async def check_dispatch_policy(
    *,
    caller_name: str,
    agent_name: str,
    task: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    depth: int,
    operation: _DelegationOperation,
    grant: DelegationGrant = "delegate",
    requested_model: str | None = None,
    resolved_model: str | None = None,
    subagent_id: str | None = None,
    session_id: str | None = None,
    has_persona_override: bool = False,
    has_tool_override: bool = False,
    dedicated_worker: bool = False,
    has_fork: bool = False,
) -> str | None:
    """Refuse one delegation the plugins' ``delegation:before_dispatch`` hooks deny, else return None.

    Check fresh work before reserving its child, and recheck before sending it on a new route. The facts come from
    what MindRoom resolved, not from the call's arguments, and no plugin may change them: it can only refuse.
    """
    location = execution_identity if execution_identity is not None else get_tool_runtime_context()
    denial = await check_delegation_dispatch(
        execution_identity=execution_identity,
        config=config,
        runtime_paths=runtime_paths,
        delegation=DelegationDispatch(
            caller_agent_name=caller_name,
            target_agent_name=agent_name,
            operation=operation,
            task=task,
            requested_model=requested_model,
            resolved_model=resolved_model,
            room_id=location.room_id if location is not None else None,
            thread_id=location.resolved_thread_id if location is not None else None,
            requester_id=location.requester_id if location is not None else None,
            session_id=session_id,
            subagent_id=subagent_id,
            grant=grant,
            depth=depth,
            has_persona_override=has_persona_override,
            has_tool_override=has_tool_override,
            dedicated_worker=dedicated_worker,
            has_fork=has_fork,
        ),
    )
    if denial is None:
        return None
    logger.info(
        "Delegation policy denied a dispatch",
        caller_agent_name=caller_name,
        target_agent_name=agent_name,
        operation=operation,
        grant=grant,
        depth=depth,
    )
    return denial


async def _check_steering_route(
    child: DelegationChild,
    note: SteeringNote,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    requested_model: str | None,
    resolved_model: str | None,
) -> str | None:
    return await _check_child_content(
        child,
        task=note.message,
        operation="steer",
        caller_name=note.caller_agent_name,
        depth=note.caller_depth,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=replace(child_execution_identity(child), agent_name=note.caller_agent_name),
        requested_model=requested_model,
        resolved_model=resolved_model,
    )


async def authorize_child_route(
    observation: ChildRunObservation,
    *,
    requested_model: str,
    resolved_model: str,
    pinned_config: Config,
    runtime_paths: RuntimePaths,
) -> str | None:
    """Authorize this turn's task and delivered parent steering before sending them on a route."""
    # A parallel tool batch can ask to switch to the same route more than once.
    async with observation.route_lock:
        config = live_delegation_config(pinned_config)
        destination = delegation_route_destination(pinned_config, resolved_model)
        stale_route = f"Model `{resolved_model}` changed during this delegated turn."
        # The hook must see the destination the adapter will actually use, not a repointed alias.
        if _destination_drifted(pinned_config, config, resolved_model, destination):
            return stale_route
        child = observation.child
        route = requested_model, resolved_model
        approval = observation.approved_routes.get(route)
        if approval is not None and approval[0] == destination:
            approved_count = approval[1]
        else:
            denial = await check_child_dispatch_policy(
                child,
                task=observation.turn_prompt,
                operation=observation.turn_operation,
                config=config,
                runtime_paths=runtime_paths,
                execution_identity=replace(child_execution_identity(child), agent_name=child.caller_agent_name),
                route=route,
            )
            if denial is not None:
                return denial
            approved_count = 0
        notes = observation.delivered_parent_steering
        # A steer's approval for the current route doesn't carry to any other route, even one used earlier in the turn.
        while approved_count < len(notes):
            denial = await check_child_dispatch_policy(
                child,
                task=notes[approved_count],
                operation="steer",
                config=config,
                runtime_paths=runtime_paths,
                execution_identity=replace(child_execution_identity(child), agent_name=child.caller_agent_name),
                route=route,
            )
            if denial is not None:
                return denial
            approved_count += 1
        # Hooks can suspend while the operator is reloading the config.
        if _destination_drifted(pinned_config, live_delegation_config(pinned_config), resolved_model, destination):
            return stale_route
        observation.approved_routes[route] = destination, approved_count
        return None


async def recheck_steering_models(
    observation: ChildRunObservation,
    notes: tuple[SteeringNote, ...],
) -> tuple[SteeringNote, ...]:
    """Keep peer notes and parent notes approved for the child's actual, still-live adapter."""
    parents = tuple(note for note in notes if not note.sender_id)
    if not parents:
        return notes
    child = observation.child
    current_requested, current_resolved = child.requested_model_name, child.model_name
    context = observation.tool_context
    snapshot = observation.pinned_config
    runtime_paths = context.runtime_paths if context is not None else observation.runtime_paths
    if snapshot is None or runtime_paths is None:
        await record_child_steering(observation.audit, parents, delivered=False)
        return tuple(note for note in notes if note.sender_id)
    config = live_delegation_config(snapshot)
    dispatch = observation.steering.dispatch_snapshot if observation.steering is not None else None
    if dispatch is None or dispatch.config is not snapshot:
        dispatch = SteeringDispatchSnapshot.capture(snapshot, runtime_paths)
    if dispatch.drifted(config, current_resolved, runtime_paths):
        await record_undelivered_child_steering(child, parents, config=config, runtime_paths=runtime_paths)
        return tuple(note for note in notes if note.sender_id)

    delivered: list[SteeringNote] = []
    dropped: list[SteeringNote] = []
    route = current_requested, current_resolved, delegation_route_destination(snapshot, current_resolved)
    for note in notes:
        if (
            note.sender_id
            or (note.approved_requested_model, note.approved_resolved_model, note.approved_destination) == route
        ):
            delivered.append(note)
            continue
        denial = await _check_steering_route(
            child,
            note,
            config,
            runtime_paths,
            requested_model=current_requested,
            resolved_model=current_resolved,
        )
        if denial is None:
            delivered.append(note)
        else:
            dropped.append(note)
    if dropped:
        await record_undelivered_child_steering(
            child,
            dropped,
            config=config,
            runtime_paths=runtime_paths,
        )
    # A hook or audit write can suspend. Return parent notes to the caller for immediate append only if still safe.
    if (
        observation.pinned_config is not snapshot
        or (child.requested_model_name, child.model_name) != (current_requested, current_resolved)
        or dispatch.drifted(live_delegation_config(snapshot), current_resolved, runtime_paths)
    ):
        await record_undelivered_child_steering(
            child,
            [note for note in delivered if not note.sender_id],
            config=config,
            runtime_paths=runtime_paths,
        )
        return tuple(note for note in delivered if note.sender_id)
    return tuple(delivered)
