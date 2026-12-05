"""Discover agents eligible to answer a requester in a Matrix room."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import nio

from mindroom.agent_descriptions import describe_agent
from mindroom.authorization import responder_candidate_entities_with_membership_refresh
from mindroom.contacts.store import is_contact_room
from mindroom.contacts.turns import contact_counterparty_agent, contact_room
from mindroom.entity_resolution import entity_identity_registry
from mindroom.responder_availability import filter_materializable_responders
from mindroom.teams.formation import resolve_live_shared_agent_names
from mindroom.tool_system.plugins import config_plugins

if TYPE_CHECKING:
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["CONTACT_STATUS_UNAVAILABLE", "available_room_agents"]

CONTACT_STATUS_UNAVAILABLE = "Error: contact status is unavailable"


@dataclass(frozen=True)
class _MatrixRoomAgent:
    """A current responder and the information needed to message it."""

    name: str
    matrix_user_id: str
    description: str
    thread_mode: str


async def available_room_agents(context: ToolRuntimeContext, room_id: str) -> list[_MatrixRoomAgent] | None:
    """Apply current ingress authorization, room scope, and runtime availability.

    Only the active counterparty agent is eligible in a contact room, regardless of ordinary responder access.
    Return None when contact status is unreadable.
    """
    context = replace(context, config=context.current_config, config_provider=None)
    config, paths, name = context.config, context.runtime_paths, context.agent_name
    registry = entity_identity_registry(config, paths)
    try:
        is_contact = contact_room(config, paths, room_id, name) is not None or is_contact_room(
            paths,
            room_id,
            include_unaccepted_inbound=False,
        )
        counterparty = (
            contact_counterparty_agent(config, paths, room_id=room_id, agent_name=name) if is_contact else None
        )
    except (OSError, ValueError):
        return None
    if is_contact:
        if counterparty is None:
            return []
        if counterparty.kind == "remote_agent":
            # The other deployment chooses its agent's thread mode.
            other_id = counterparty.id
            return [_MatrixRoomAgent(other_id, other_id, "An agent of another MindRoom deployment.", "thread")]
        candidates = [registry.current_id(counterparty.id)]
    else:
        target_room = context.room if room_id == context.room_id else None
        room = target_room or context.client.rooms.get(room_id) or nio.MatrixRoom(room_id, own_user_id="")
        if room_id == context.room_id:
            candidates = await context.responder_candidates_for_current_room(room, context.requester_id)
        else:
            candidates = await responder_candidate_entities_with_membership_refresh(
                context.client,
                room,
                context.requester_id,
                context.config,
                context.runtime_paths,
                context.require_agent_reply_memberships(),
            )
    if context.orchestrator is not None:
        candidates = filter_materializable_responders(
            candidates,
            context.config,
            context.runtime_paths,
            materializable_agent_names=resolve_live_shared_agent_names(context.orchestrator, config=context.config),
            live_entity_names=context.orchestrator.running_entity_names(),
        )
    agents: dict[str, _MatrixRoomAgent] = {}
    tools = config_plugins(context.config, context.runtime_paths).tools
    for candidate in candidates:
        name = registry.current_entity_name_for_user_id(candidate.full_id, include_router=False)
        if name in context.config.agents or name in context.config.teams:
            agents[name] = _MatrixRoomAgent(
                name=name,
                matrix_user_id=candidate.full_id,
                description=describe_agent(name, context.config, tools),
                thread_mode=context.config.get_entity_thread_mode(name, context.runtime_paths, room_id=room_id),
            )
    return [agents[name] for name in sorted(agents)]
